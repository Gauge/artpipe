#!/usr/bin/env python3
"""Round the visible skin of a finished figure: every triangle of head, neck and hands becomes four.

python tools/artpipe/finer_skin.py dressed.glb dressed_fine.glb --model 4-model/model.npz

Everything else in the file stays: clothes, bones, clips, materials. Old points keep their places. The weights, colours, normals and
shapes of a new point are the mean of the two ends of its edge, so it moves in every pose as its surroundings do. Triangles beside
the finer part are divided where they touch it, so no gap opens. --model names the points of lids, lips and mouth, whose edges
stay straight."""

import argparse
import json
import struct
from pathlib import Path

if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np

import glbcheck

PARTS = (
    "head",
    "neck",
    "jaw",
    "Eye",
    "Hand",
    "Thumb",
    "Index",
    "Middle",
    "Ring",
    "Little",
)
FLAT = ("lid", "lip", "mouth")
PASSES, SHORT = 3, 0.003  # a shorter edge, as a share of the figure's height, shows no corner
TYPES = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDE = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


class File:
    """A GLB whose accessors can be read and replaced."""

    def __init__(self, path):
        self.doc, blob, _ = glbcheck._parse_glb_container(Path(path))
        if any("uri" in b for b in self.doc.get("buffers", [])):
            raise ValueError("Give one GLB file that holds all its data.")
        self.parts = [
            blob[v.get("byteOffset", 0) : v.get("byteOffset", 0) + v["byteLength"]]
            for v in self.doc["bufferViews"]
        ]

    def read(self, i):
        a = self.doc["accessors"][i]
        wide, kind = WIDE[a["type"]], np.dtype(TYPES[a["componentType"]])
        out = np.zeros((a["count"], wide), kind)
        if "bufferView" in a:
            view = self.doc["bufferViews"][a["bufferView"]]
            data, start = self.parts[a["bufferView"]], a.get("byteOffset", 0)
            step = view.get("byteStride", wide * kind.itemsize)
            out[:] = np.ndarray(out.shape, kind, data, start, (step, kind.itemsize))
        if few := a.get("sparse"):
            n, rows, values = few["count"], few["indices"], few["values"]
            at = np.frombuffer(
                self.parts[rows["bufferView"]],
                TYPES[rows["componentType"]],
                n,
                rows.get("byteOffset", 0),
            )
            out[at] = np.frombuffer(
                self.parts[values["bufferView"]],
                kind,
                n * wide,
                values.get("byteOffset", 0),
            ).reshape(n, wide)
        if a.get("normalized"):
            out = out.astype(np.float32) / np.iinfo(kind).max
        return out

    def view(self, data, target=None):
        self.parts.append(np.ascontiguousarray(data).tobytes())
        self.doc["bufferViews"].append(
            {
                "buffer": 0,
                "byteLength": len(self.parts[-1]),
                **({"target": target} if target else {}),
            }
        )
        return len(self.parts) - 1

    def add(self, data, target=34962, bounds=False, sparse=False):
        kind = {np.dtype(t): c for c, t in TYPES.items()}[data.dtype]
        a = {
            "componentType": kind,
            "count": len(data),
            "type": {v: k for k, v in WIDE.items()}[data.shape[1]],
        }
        if sparse:
            rows = np.flatnonzero(np.abs(data).max(1) > 1e-7)
            rows = rows if len(rows) else np.zeros(1, int)
            a["sparse"] = {
                "count": len(rows),
                "indices": {
                    "bufferView": self.view(rows.astype(np.uint32)),
                    "componentType": 5125,
                },
                "values": {"bufferView": self.view(data[rows])},
            }
        else:
            a["bufferView"] = self.view(data, target)
        if bounds:
            a["min"], a["max"] = data.min(0).tolist(), data.max(0).tolist()
        self.doc["accessors"].append(a)
        return len(self.doc["accessors"]) - 1

    def save(self, path):
        """Write only what is still used."""
        doc = self.doc
        used = set()
        for mesh in doc.get("meshes", []):
            for p in mesh["primitives"]:
                used |= {
                    *p["attributes"].values(),
                    *(v for t in p.get("targets", []) for v in t.values()),
                }
                used |= {p["indices"]} if "indices" in p else set()
        used |= {
            s["inverseBindMatrices"]
            for s in doc.get("skins", [])
            if "inverseBindMatrices" in s
        }
        for clip in doc.get("animations", []):
            used |= {s[k] for s in clip["samplers"] for k in ("input", "output")}
        new = {old: i for i, old in enumerate(sorted(used))}
        doc["accessors"] = [doc["accessors"][i] for i in sorted(used)]
        for mesh in doc.get("meshes", []):
            for p in mesh["primitives"]:
                p["attributes"] = {k: new[v] for k, v in p["attributes"].items()}
                if "targets" in p:
                    p["targets"] = [
                        {k: new[v] for k, v in t.items()} for t in p["targets"]
                    ]
                if "indices" in p:
                    p["indices"] = new[p["indices"]]
        for skin in doc.get("skins", []):
            if "inverseBindMatrices" in skin:
                skin["inverseBindMatrices"] = new[skin["inverseBindMatrices"]]
        for clip in doc.get("animations", []):
            for s in clip["samplers"]:
                s["input"], s["output"] = new[s["input"]], new[s["output"]]
        holders = [a for a in doc["accessors"] if "bufferView" in a]
        holders += [
            a["sparse"][k]
            for a in doc["accessors"]
            if "sparse" in a
            for k in ("indices", "values")
        ]
        holders += [i for i in doc.get("images", []) if "bufferView" in i]
        keep = sorted({h["bufferView"] for h in holders})
        place, views, blob = {}, [], bytearray()
        for i in keep:
            blob += b"\0" * (-len(blob) % 4)
            place[i] = len(views)
            views.append(
                {**doc["bufferViews"][i], "buffer": 0, "byteOffset": len(blob)}
            )
            blob += self.parts[i]
        for h in holders:
            h["bufferView"] = place[h["bufferView"]]
        blob += b"\0" * (-len(blob) % 4)
        doc["bufferViews"], doc["buffers"] = views, [{"byteLength": len(blob)}]
        text = json.dumps(doc, separators=(",", ":")).encode()
        text += b" " * (-len(text) % 4)
        with Path(path).open("wb") as f:
            f.write(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(blob)))
            f.write(struct.pack("<I4s", len(text), b"JSON") + text)
            f.write(struct.pack("<I4s", len(blob), b"BIN\0") + bytes(blob))


def split(tris, same, chosen):
    """Divide the chosen triangles into four and those beside them where they touch.

    same: number of the place of every point, equal for points apart only at a seam. Returns the new triangles and the two ends
    of every new point; new points are numbered after the old ones."""
    sides = tris[:, [[0, 1], [1, 2], [2, 0]]]
    place = np.sort(same[sides], 2)
    key = place[..., 0].astype(np.int64) * (int(same.max()) + 1) + place[..., 1]
    cut = np.isin(key, np.unique(key[chosen]))
    ends, back = np.unique(np.sort(sides[cut], 1), axis=0, return_inverse=True)
    mid = np.full(cut.shape, -1)
    mid[cut] = back.reshape(-1) + len(same)
    out = [tris[~cut.any(1)]]
    whole = cut.all(1)
    (a, b, c), (ab, bc, ca) = tris[whole].T, mid[whole].T
    out += [np.c_[a, ab, ca], np.c_[ab, b, bc], np.c_[ca, bc, c], np.c_[ab, bc, ca]]
    for k in range(
        3
    ):  # turned so that the first side is the one cut alone, or the third the one left whole
        order = [k, (k + 1) % 3, (k + 2) % 3]
        t, m, d = tris[:, order], mid[:, order], cut[:, order]
        one = d[:, 0] & ~d[:, 1] & ~d[:, 2]
        out += [
            np.c_[t[one, 0], m[one, 0], t[one, 2]],
            np.c_[m[one, 0], t[one, 1], t[one, 2]],
        ]
        two = d[:, 0] & d[:, 1] & ~d[:, 2]
        out += [
            np.c_[m[two, 0], t[two, 1], m[two, 1]],
            np.c_[t[two, 0], m[two, 0], m[two, 1]],
            np.c_[t[two, 0], m[two, 1], t[two, 2]],
        ]
    return np.concatenate(out), ends


def places(points):
    """The same number for points that lie on each other."""
    _, first, same = np.unique(points, axis=0, return_index=True, return_inverse=True)
    return same.reshape(-1), first


def directions(points, tris, same):
    """Where the skin looks at every point, the same on both sides of a seam."""
    face = np.cross(
        points[tris[:, 1]] - points[tris[:, 0]], points[tris[:, 2]] - points[tris[:, 0]]
    )
    n = np.zeros((same.max() + 1, 3))
    for k in range(3):
        np.add.at(n, same[tris[:, k]], face)
    return (n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20))[same]


def bent(points, tris, same, corner):
    """Triangles with an edge along which the skin turns by more than corner degrees. A crease is no roundness, and a short edge shows no corner."""
    n = directions(points, tris, same)
    turn = [(n[tris[:, a]] * n[tris[:, b]]).sum(1) for a, b in ((0, 1), (1, 2), (2, 0))]
    turn = np.stack(turn, 1)
    long = np.linalg.norm(points[tris] - points[np.roll(tris, -1, 1)], axis=2)
    return (
        (turn < np.cos(np.radians(corner)))
        & (turn > 0.5)
        & (long > SHORT * np.ptp(points, 0).max())
    ).any(1)


def rounded(points, tris, same, ends, flat):
    """Middle of every edge, moved half of the way to the planes of both ends: on a ball that is the ball itself."""
    n = directions(points, tris, same)
    one, two = points[ends[:, 0]], points[ends[:, 1]]
    p, q = n[ends[:, 0]], n[ends[:, 1]]
    middle = (one + two) / 2
    out = (
        -(
            ((middle - one) * p).sum(1)[:, None] * p
            + ((middle - two) * q).sum(1)[:, None] * q
        )
        / 4
    )
    out *= np.clip(((p * q).sum(1) - 0.5) / 0.3, 0, 1)[:, None]  # a crease stays one
    out[flat[ends].any(1)] = 0
    return middle + out


def mix_weights(joints, weights, ends):
    """The mean of two sets of joints and weights, the four strongest of it."""
    j = joints[ends].reshape(len(ends), -1).astype(np.int64)
    w = weights[ends].reshape(len(ends), -1).astype(float) / 2
    order = np.argsort(j, 1, kind="stable")
    j, w = np.take_along_axis(j, order, 1), np.take_along_axis(w, order, 1)
    for k in range(j.shape[1] - 1, 0, -1):  # equal joints lie side by side
        again = j[:, k] == j[:, k - 1]
        w[again, k - 1] += w[again, k]
        w[again, k] = 0
    best = np.argsort(-w, 1, kind="stable")[:, :4]
    j, w = np.take_along_axis(j, best, 1), np.take_along_axis(w, best, 1)
    j[w <= 0] = 0
    return j.astype(joints.dtype), (
        w / np.maximum(w.sum(1, keepdims=True), 1e-12)
    ).astype(np.float32)


def finer(source, target, model=None, mesh="skin", parts=PARTS, corner=None):
    """Write target with finer skin. parts: beginnings or pieces of bone names whose skin is refined, or None for all of it.

    corner: divide further, but only where the skin still bends more than so many degrees along an edge."""
    f = File(source)
    doc = f.doc
    found = [i for i, m in enumerate(doc["meshes"]) if m.get("name") == mesh]
    if len(found) != 1:
        raise ValueError(f"The file needs exactly one mesh named {mesh}.")
    known = None
    if model is not None:
        with np.load(model) as z:
            hit = np.array([str(r).startswith(FLAT) for r in z["region"]])
            known = z["points"][hit]
    node = next(
        (n for n in doc["nodes"] if n.get("mesh") == found[0] and "skin" in n), None
    )
    names = (
        [doc["nodes"][j].get("name", "") for j in doc["skins"][node["skin"]]["joints"]]
        if node
        else []
    )
    before = after = 0
    flat = np.zeros(0, bool)
    for prim in doc["meshes"][found[0]]["primitives"]:
        if prim.get("mode", 4) != 4 or "indices" not in prim:
            raise ValueError("The skin must be made of plain triangles with indices.")
        for n in range(1 if corner is None else PASSES):
            at = prim["attributes"]
            x = f.read(at["POSITION"]).astype(np.float64)
            tris = f.read(prim["indices"]).reshape(-1, 3).astype(np.int64)
            same, _ = places(x)
            chosen = np.ones(len(tris), bool)
            if parts is not None:
                if not names:
                    raise ValueError("The skin has no bones to tell head and hands by.")
                own = np.array([any(p in b for p in parts) for b in names])
                sets = [k for k in at if k.startswith("JOINTS_")]
                share = sum(
                    (
                        own[f.read(at[k]).astype(int)]
                        * f.read(at[k.replace("JOINTS", "WEIGHTS")])
                    ).sum(1)
                    for k in sets
                )
                chosen = (share[tris] > 0.5).all(1)
            if n:
                chosen &= bent(x, tris, same, corner)
                if not chosen.any():
                    break
            else:
                flat = np.zeros(len(x), bool)
                if known is not None and len(known):
                    from scipy.spatial import cKDTree

                    flat = cKDTree(known).query(x)[0] < 1e-5 * np.ptp(x, 0).max()
            new, ends = split(tris, same, chosen)
            before += 0 if n else len(tris)
            after += len(new) - (len(tris) if n else 0)
            flat = np.r_[flat, flat[ends].any(1)]
            prim["indices"] = f.add(new.reshape(-1, 1).astype(np.uint32), 34963)
            if "JOINTS_1" in at:
                raise ValueError("Points with more than four bones are not read.")
            fresh = {}
            for name, i in at.items():
                old = f.read(i)
                if name in ("JOINTS_0", "WEIGHTS_0"):
                    continue
                more = old[ends].astype(np.float64).mean(1)
                if name == "POSITION":
                    more = rounded(x, tris, same, ends, flat)
                elif name == "NORMAL":
                    more /= np.maximum(
                        np.linalg.norm(more, axis=1, keepdims=True), 1e-12
                    )
                elif name == "TANGENT":
                    more[:, 3] = np.sign(old[ends[:, 0], 3])
                all_ = np.concatenate([old, more]).astype(np.float32)
                fresh[name] = f.add(all_, bounds=name == "POSITION")
            if "JOINTS_0" in at:
                j, w = f.read(at["JOINTS_0"]), f.read(at["WEIGHTS_0"]).astype(np.float32)
                jj, ww = mix_weights(j, w, ends)
                fresh["JOINTS_0"], fresh["WEIGHTS_0"] = (
                    f.add(np.r_[j, jj]),
                    f.add(np.r_[w, ww]),
                )
            prim["attributes"] = fresh
            for shape in prim.get("targets", []):
                for name, i in shape.items():
                    old = f.read(i).astype(np.float32)
                    shape[name] = f.add(
                        np.r_[old, old[ends].mean(1)],
                        bounds=name == "POSITION",
                        sparse=True,
                    )
    f.save(target)
    return {"triangles": [before, after]}


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("source", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument(
        "--model",
        type=Path,
        help="model.npz of step 4: its lids, lips and mouth keep straight edges",
    )
    p.add_argument("--mesh", default="skin", help="name of the skin's mesh")
    p.add_argument(
        "--all",
        action="store_true",
        help="refine all skin, not only head, neck and hands",
    )
    p.add_argument(
        "--corner",
        type=float,
        help="divide up to three times, until the skin bends less than so many degrees along an edge, such as 6",
    )
    a = p.parse_args()
    if a.source.resolve() == a.target.resolve():
        p.error(
            "The finer figure needs a file of its own; the plain one stays beside it."
        )
    print(
        json.dumps(
            finer(
                a.source,
                a.target,
                a.model,
                a.mesh,
                None if a.all else PARTS,
                a.corner,
            )
        )
    )


if __name__ == "__main__":
    main()

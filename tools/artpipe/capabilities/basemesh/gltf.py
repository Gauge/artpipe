"""Write one self-contained skinned glTF binary with named parts, sparse morphs and PNG textures."""
import hashlib
import io

import numpy as np

import spatial

FLOAT, USHORT, UINT, UBYTE = 5126, 5123, 5125, 5121
TYPES = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4", 16: "MAT4"}
DTYPES = {FLOAT: "<f4", USHORT: "<u2", UINT: "<u4", UBYTE: "u1"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Writer:
    def __init__(self):
        self.buf = spatial.GLBuffer()
        self.doc = {"asset": {"version": "2.0", "generator": "artpipe charbase"}, "scene": 0,
                    "scenes": [{"nodes": []}], "nodes": [], "meshes": [], "materials": [],
                    "accessors": [], "skins": []}
        self.hashes = {}

    def accessor(self, values, ctype, *, target=None, minmax=False, normalized=False):
        arr = np.ascontiguousarray(values, DTYPES[ctype])
        width = 1 if arr.ndim == 1 else arr.shape[1]
        data = arr.tobytes()
        view = self.buf.append(data, target)
        acc = {"bufferView": view, "componentType": ctype, "count": len(arr), "type": TYPES[width]}
        if normalized:
            acc["normalized"] = True
        if minmax:
            flat = arr.reshape(len(arr), -1)
            acc["min"] = flat.min(0).astype(float).tolist()
            acc["max"] = flat.max(0).astype(float).tolist()
        self.doc["accessors"].append(acc)
        return len(self.doc["accessors"]) - 1, digest(data)

    def sparse(self, delta):
        """Sparse VEC3 float accessor holding only nonzero rows."""
        delta = np.asarray(delta, "<f4")
        rows = np.flatnonzero(np.abs(delta).max(1) > 0)
        if not len(rows):
            rows = np.array([0])
        idx = rows.astype("<u4").tobytes()
        val = np.ascontiguousarray(delta[rows]).tobytes()
        acc = {"componentType": FLOAT, "count": len(delta), "type": "VEC3",
               "min": delta.min(0).astype(float).tolist(), "max": delta.max(0).astype(float).tolist(),
               "sparse": {"count": len(rows),
                          "indices": {"bufferView": self.buf.append(idx), "componentType": UINT},
                          "values": {"bufferView": self.buf.append(val)}}}
        self.doc["accessors"].append(acc)
        return len(self.doc["accessors"]) - 1, digest(idx + val)

    def image(self, png):
        view = self.buf.append(png)
        self.doc.setdefault("images", []).append({"bufferView": view, "mimeType": "image/png"})
        if not self.doc.get("samplers"):
            self.doc["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
        self.doc.setdefault("textures", []).append({"sampler": 0, "source": len(self.doc["images"]) - 1})
        return len(self.doc["textures"]) - 1

    def material(self, name, *, color=(1, 1, 1, 1), texture=None, alpha=None, double=False, glow=None):
        pbr = {"baseColorFactor": [float(c) for c in color], "metallicFactor": 0.0, "roughnessFactor": 0.8}
        if texture is not None:
            pbr["baseColorTexture"] = {"index": texture}
        mat = {"name": name, "pbrMetallicRoughness": pbr, "doubleSided": bool(double)}
        if glow is not None:
            mat.update(emissiveTexture={"index": glow}, emissiveFactor=[1.0, 1.0, 1.0])
        if alpha:
            mat["alphaMode"] = alpha
        self.doc["materials"].append(mat)
        return len(self.doc["materials"]) - 1

    def joints(self, names, heads, parents, extras=None):
        """Translation-only joint nodes. Returns node indices in input order."""
        first = len(self.doc["nodes"])
        for i, name in enumerate(names):
            p = parents[i]
            t = heads[i] - (heads[p] if p >= 0 else 0)
            node = {"name": name, "translation": [float(x) for x in t]}
            if extras and name in extras:
                node["extras"] = extras[name]
            self.doc["nodes"].append(node)
        for i, p in enumerate(parents):
            if p >= 0:
                self.doc["nodes"][first + p].setdefault("children", []).append(first + i)
            else:
                self.doc["scenes"][0]["nodes"].append(first + i)
        inverse = np.zeros((len(names), 4, 4), np.float32)
        inverse[:] = np.eye(4)
        inverse[:, 3, :3] = -heads  # column-major storage of a translation matrix
        acc, _ = self.accessor(inverse.reshape(len(names), 16), FLOAT)
        self.doc["skins"].append({"joints": list(range(first, first + len(names))),
                                  "inverseBindMatrices": acc, "skeleton": first})
        return list(range(first, first + len(names)))

    def mesh(self, part):
        """part: dict(name, positions, normals, uvs, indices, joints, weights, morphs, material)."""
        hashes = {}
        attrs = {}
        attrs["POSITION"], hashes["POSITION"] = self.accessor(part["positions"], FLOAT, target=34962, minmax=True)
        attrs["NORMAL"], hashes["NORMAL"] = self.accessor(part["normals"], FLOAT, target=34962)
        if part.get("uvs") is not None:
            attrs["TEXCOORD_0"], hashes["TEXCOORD_0"] = self.accessor(part["uvs"], FLOAT, target=34962)
        attrs["JOINTS_0"], hashes["JOINTS_0"] = self.accessor(part["joints"], USHORT, target=34962)
        attrs["WEIGHTS_0"], hashes["WEIGHTS_0"] = self.accessor(part["weights"], FLOAT, target=34962)
        idx, hashes["indices"] = self.accessor(np.asarray(part["indices"]).reshape(-1), UINT, target=34963)
        prim = {"attributes": attrs, "indices": idx, "material": part["material"], "mode": 4}
        names = []
        if part.get("morphs"):
            prim["targets"] = []
            for name, delta in part["morphs"].items():
                acc, h = self.sparse(delta)
                prim["targets"].append({"POSITION": acc})
                hashes["morph:" + name] = h
                names.append(name)
        mesh = {"name": part["name"], "primitives": [prim]}
        if names:
            mesh["extras"] = {"targetNames": names}
            mesh["weights"] = [0.0] * len(names)
        self.doc["meshes"].append(mesh)
        node = {"name": part["name"], "mesh": len(self.doc["meshes"]) - 1, "skin": 0}
        if part.get("extras"):
            node["extras"] = part["extras"]
        self.doc["nodes"].append(node)
        self.doc["scenes"][0]["nodes"].append(len(self.doc["nodes"]) - 1)
        self.hashes[part["name"]] = hashes
        return len(self.doc["nodes"]) - 1

    def write(self, path, extras=None):
        if extras:
            self.doc["asset"]["extras"] = extras
        if not self.doc.get("images"):
            self.doc.pop("images", None)
        self.buf.write(path, self.doc)


def png_bytes(image):
    out = io.BytesIO()
    image.save(out, format="PNG", optimize=False, compress_level=6)
    return out.getvalue()

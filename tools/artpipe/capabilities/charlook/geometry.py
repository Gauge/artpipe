"""Smooth normals on the selected primitives without re-indexing any mesh."""
import numpy as np

import glbcheck


def read(doc, data, index):
    a = doc["accessors"][index]
    def array(desc):
        return glbcheck._read_accessor_array(0, [desc], doc["bufferViews"], [data])

    values = array(a)
    # Blender writes sparse deltas, often with an implicit all-zero base.
    if "sparse" in a:
        sparse = a["sparse"]
        ids = array(dict(sparse["indices"], type="SCALAR", count=sparse["count"]))
        updates = array(dict(sparse["values"], type=a["type"], componentType=a["componentType"],
                             count=sparse["count"]))
        if ids[-1] >= a["count"] or np.any(ids[1:] <= ids[:-1]):
            raise ValueError("Invalid sparse attribute indices")
        values = (np.zeros((a["count"], *updates.shape[1:]), dtype=updates.dtype)
                  if values is None else values.copy())
        values[ids] = updates
    if values is None:
        raise ValueError("Missing attribute data")
    if a.get("normalized"):
        return values.astype(float) / np.iinfo(values.dtype).max
    return values


def unit(rows, fallback):
    lengths = np.linalg.norm(rows, axis=1, keepdims=True)
    return np.divide(rows, lengths, out=fallback.astype(float), where=lengths > 1e-10)


def smooth(doc, buf, prim, amount, adjust=None):
    """Rebuild NORMAL from the author's basis: optional smoothing, then an optional adjust(normals)."""
    attrs = prim["attributes"]
    if prim.get("mode", 4) != 4 or "NORMAL" not in attrs:
        raise ValueError("Normal edits need triangles with NORMAL")
    targets = prim.get("targets", [])
    # Keep the author's basis for successive patches, including a return to zero.
    original = prim.setdefault("extras", {}).setdefault("artpipeNormals", {
        "base": attrs["NORMAL"], "targets": [t.get("NORMAL") for t in targets]})
    if not amount and adjust is None:
        attrs["NORMAL"] = original["base"]
        for target, index in zip(targets, original["targets"], strict=True):
            if index is not None:
                target["NORMAL"] = index
        return

    def load(index):
        return read(doc, buf.data, index).astype(float)

    def store(values):
        index = len(doc["accessors"])
        doc["accessors"].append(dict(bufferView=buf.append(values.astype("<f4").tobytes(), 34962),
                                     count=len(values), componentType=5126, type="VEC3"))
        return index

    points = load(attrs["POSITION"])
    indices = (read(doc, buf.data, prim["indices"]).copy() if "indices" in prim else np.arange(len(points)))
    _, weld = np.unique(points, axis=0, return_inverse=True)
    weld = weld.ravel()
    corners = weld[indices.reshape(-1, 3)]
    count = weld.max() + 1

    def filtered(normals):
        if not amount:
            normals = unit(normals, normals)
        else:
            # Each triangle contributes its corners to the same one-ring average.
            pooled = np.zeros((count, 3))
            np.add.at(pooled, weld, normals)
            pooled = unit(pooled, np.zeros_like(pooled))
            for _ in range(3):
                accum = np.zeros_like(pooled)
                np.add.at(accum, corners, pooled[corners].sum(axis=1)[:, None, :])
                pooled = unit(accum, pooled)
            normals = unit(normals*(1-amount) + pooled[weld]*amount, normals)
        return adjust(normals) if adjust else normals

    source = load(original["base"])
    basis = filtered(source)
    attrs["NORMAL"] = store(basis)
    for target, index in zip(targets, original["targets"], strict=True):
        if index is not None:
            target["NORMAL"] = store(filtered(source + load(index)) - basis)

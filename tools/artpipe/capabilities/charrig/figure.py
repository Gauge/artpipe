"""Read a figure in the shared hm08 layout from its GLB: every corner back to its vertex of the base mesh."""

from types import SimpleNamespace

import numpy as np

import glbcheck
from capabilities.charbase import base as charbase

PIECES = ("skin", "eye_l", "eye_r", "teeth_up", "teeth_low", "tongue")
GROUPS = {
    "skin": "body",
    "teeth_up": "helper-upper-teeth",
    "teeth_low": "helper-lower-teeth",
    "tongue": "helper-tongue",
}
UNITS = "targets/expression/units/"


def base():
    return charbase.load(charbase.archive())


def units(shared):
    """The CC0 expression units, mean of the three heads they were made for."""
    names = sorted(
        {
            k.split("/")[-1][: -len(".target.gz")]
            for k in shared.assets.files
            if k.startswith(UNITS)
        }
    )
    out = {}
    for name in names:
        whole = np.zeros_like(shared.rest)
        for race in charbase.RACES:
            i, d = shared.target(f"expression/units/{race}/{name}.target.gz")
            whole[np.asarray(i)] += np.asarray(d) / len(charbase.RACES)
        i = np.flatnonzero(np.abs(whole).max(1) > 1e-4)
        out[name] = i, whole[i]
    return shared.rest, out


def look(doc, blob, prim):
    """The painted picture on a piece and how it is laid on, or None for a plain piece."""
    if prim.get("material") is None:
        return None
    material = doc["materials"][prim["material"]]
    surface = material.get("pbrMetallicRoughness", {})
    chart = surface.get("baseColorTexture")
    if chart is None or chart.get("texCoord", 0):
        return None
    texture = doc["textures"][chart["index"]]
    image = doc["images"][texture["source"]]
    view = doc["bufferViews"][image["bufferView"]]
    start = view.get("byteOffset", 0)
    return SimpleNamespace(
        image=bytes(blob[start : start + view["byteLength"]]),
        mime=image["mimeType"],
        sampler=doc["samplers"][texture["sampler"]] if "sampler" in texture else None,
        factor=surface.get("baseColorFactor", [1, 1, 1, 1]),
        roughness=surface.get("roughnessFactor", 1),
    )


def read(path, shared=None):
    doc, blob, _ = glbcheck._parse_glb_container(path)

    def get(i):
        return np.asarray(
            glbcheck._read_accessor_array(
                i, doc["accessors"], doc["bufferViews"], [blob]
            )
        )

    if not doc.get("skins"):
        raise ValueError(
            "The figure needs joints and weights. Give the base model with its bones."
        )
    skin = doc["skins"][0]
    names = [doc["nodes"][j].get("name", "") for j in skin["joints"]]
    where = {node: i for i, node in enumerate(skin["joints"])}
    parents = np.full(len(names), -1)
    for i, node in enumerate(doc["nodes"]):
        for child in node.get("children", []):
            if child in where and i in where:
                parents[where[child]] = where[i]
    a = doc["accessors"][skin["inverseBindMatrices"]]
    start = doc["bufferViews"][a["bufferView"]].get("byteOffset", 0) + a.get(
        "byteOffset", 0
    )
    bind = (
        np.frombuffer(blob, "<f4", 16 * a["count"], start)
        .reshape(-1, 4, 4)
        .transpose(0, 2, 1)
        .astype(float)
    )
    heads = np.linalg.inv(bind)[:, :3, 3]
    if np.abs(bind[:, :3, :3] - np.eye(3)).max() > 1e-3:
        raise ValueError("The bones must rest without a turn, as in the shared layout.")
    meshes = {m.get("name"): m for m in doc["meshes"]}
    missing = [p for p in PIECES if p not in meshes]
    if missing:
        raise ValueError(
            f"The figure lacks {', '.join(missing)}. Use a model in the shared hm08 layout with face, eyes, teeth and tongue."
        )
    shared = shared or base()
    points, weights, quads, ids, piece, uv, uv_faces = [], [], [], [], [], [], []
    count, coords, looks = 0, 0, {}
    for k, name in enumerate(PIECES):
        prim = meshes[name]["primitives"][0]
        at = prim["attributes"]
        looks[name] = look(doc, blob, prim)
        x, st = get(at["POSITION"]).astype(float), get(at["TEXCOORD_0"]).astype(float)
        w = np.zeros((len(x), len(names)))
        np.add.at(
            w,
            (np.arange(len(x))[:, None], get(at["JOINTS_0"]).astype(int)),
            get(at["WEIGHTS_0"]).astype(float),
        )
        tri = get(prim["indices"]).reshape(-1, 3).astype(int)
        if name in GROUPS:
            corner = shared.faces[GROUPS[name]]
            keys, inverse = np.unique(
                corner.reshape(-1, 2), axis=0, return_inverse=True
            )
            flat = shared.uvs[keys[:, 1]]
            if (
                len(keys) != len(x)
                or min(
                    np.abs(st - flat).max(),
                    np.abs(st - np.c_[flat[:, 0], 1 - flat[:, 1]]).max(),
                )
                > 1e-4
            ):
                raise ValueError(f"{name} does not follow the shared hm08 layout.")
            own, first, back = np.unique(
                keys[:, 0], return_index=True, return_inverse=True
            )
            q = inverse.reshape(-1, 4)
        else:  # an eyeball: vertices apart only at its seam count as one
            _, first, back = np.unique(
                np.round(x, 6), axis=0, return_index=True, return_inverse=True
            )
            own, q = np.full(len(first), -1), np.c_[tri, tri[:, 2]]
        back = back.reshape(-1)
        points.append(x[first])
        weights.append(w[first] / np.maximum(w[first].sum(1, keepdims=True), 1e-9))
        ids.append(own)
        piece.append(np.full(len(own), k))
        quads.append(back[q] + count)
        uv.append(st)
        uv_faces.append(q + coords)
        count, coords = count + len(own), coords + len(x)
    out = SimpleNamespace(
        points=np.concatenate(points),
        faces=np.concatenate(quads),
        weights=np.concatenate(weights),
        base_ids=np.concatenate(ids),
        piece=np.concatenate(piece),
        pieces=list(PIECES),
        names=names,
        heads=heads,
        parents=parents,
        uv=np.concatenate(uv),
        uv_faces=np.concatenate(uv_faces),
        looks={k: v for k, v in looks.items() if v},
    )
    out.eyes = np.array(
        [
            (p.min(0) + p.max(0)) / 2
            for p in (out.points[out.piece == 1], out.points[out.piece == 2])
        ]
    )
    return out

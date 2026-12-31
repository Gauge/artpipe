"""Transfer the support's joint weights in rest space, by bone name."""

import numpy as np
from scipy.spatial import cKDTree
import trimesh
import glbcheck


def cloth_weights(paths, bones, *, restrict_trunk=True):
    triangles, joints, weights = [], [], []
    blocked = np.array(
        [i >= 14 and not name.endswith("UpperLegTwist") for i, name in enumerate(bones)]
    )
    if not restrict_trunk:
        blocked[:] = False
    for path in paths:
        doc, blob, _ = glbcheck._parse_glb_container(path)
        if not doc.get("skins"):
            continue
        skin = doc["skins"][0]
        remap = np.array([bones.index(doc["nodes"][j]["name"]) for j in skin["joints"]])

        def read(i):
            return np.asarray(
                glbcheck._read_accessor_array(
                    i, doc["accessors"], doc["bufferViews"], [blob]
                )
            )

        for mesh in doc["meshes"]:
            for pr in mesh["primitives"]:
                attr = pr["attributes"]
                if "WEIGHTS_0" not in attr:
                    continue
                f = read(pr["indices"]).reshape(-1, 3)
                j = remap[read(attr["JOINTS_0"])]
                w = read(attr["WEIGHTS_0"])
                f = f[((w * blocked[j]).sum(1)[f] < 0.35).all(1)]
                if not len(f):
                    continue
                triangles.append(read(attr["POSITION"])[f])
                joints.append(j[f])
                weights.append(w[f])
    if not triangles:
        return None
    tr, joint, weight = map(np.vstack, (triangles, joints, weights))
    count = min(16, len(tr))
    tree = cKDTree(tr.mean(1))

    def transfer(points):
        values = []
        for p in np.array_split(points, len(points) // 1200 + 1):
            ids = tree.query(p, k=count)[1].reshape(-1, count)
            hits = trimesh.triangles.closest_point(
                tr[ids].reshape(-1, 3, 3), np.repeat(p, count, axis=0)
            ).reshape(-1, count, 3)
            distance = np.linalg.norm(hits - p[:, None], axis=2)
            row = np.arange(len(p))
            col = distance.argmin(1)
            ix = ids[row, col]
            bary = trimesh.triangles.points_to_barycentric(tr[ix], hits[row, col])
            w = np.zeros((len(p), len(bones)))
            np.add.at(w, (row[:, None, None], joint[ix]), weight[ix] * bary[:, :, None])
            w[:, blocked] = 0
            w[distance.min(1) > 0.04] = 0
            values.append(np.nan_to_num(w.clip(0)))
        return np.vstack(values)

    return transfer

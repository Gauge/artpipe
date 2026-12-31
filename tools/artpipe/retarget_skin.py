"""Keep split vertices on opposite sides of a skin seam together in motion."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

import glbcheck


def seam_groups(positions, faces):
    """Join only endpoints of exactly two oppositely wound copies of an edge."""
    _, labels = np.unique(positions, axis=0, return_inverse=True)
    labels = labels.reshape(-1)
    edges = np.column_stack((faces.ravel(), np.roll(faces, -1, axis=1).ravel()))
    a, b = labels[edges].T.astype(np.int64)
    keys = np.minimum(a, b) * len(labels) + np.maximum(a, b)
    order = keys.argsort()
    starts = np.flatnonzero(np.r_[True, np.diff(keys[order]) != 0])
    pairs = starts[np.diff(starts, append=len(order)) == 2]
    i, j = order[pairs], order[pairs + 1]
    opposite = (a[i] == b[j]) & (a[j] == b[i]) & (a[i] != b[i])
    left, right = edges[i[opposite]].ravel(), edges[j[opposite], ::-1].ravel()

    # Several UV islands may meet at one vertex. Do not join shells which
    # merely touch at a point or meet at a non-manifold edge.
    parent = {}

    def root(v):
        while v in parent:
            v = parent[v]
        return v

    split = left != right
    for u, v in zip(left[split], right[split]):
        u, v = root(u), root(v)
        if u != v:
            parent[u] = v
    groups = defaultdict(list)
    for v in parent:
        groups[root(v)].append(v)
    for v, copies in groups.items():
        yield [v, *copies]


def split_weight_groups(positions, faces, joints, weights):
    for group in seam_groups(positions, faces):
        if not ((joints[group] == joints[group[0]]).all() and
                (weights[group] == weights[group[0]]).all()):
            yield group


def reconcile(positions, faces, joints, weights):
    """Average influences by joint, retaining the bound primitive's influence cap."""
    limit = int(np.count_nonzero(weights, axis=1).max(initial=0))
    changed = 0
    for group in split_weight_groups(positions, faces, joints, weights):
        total = defaultdict(float)
        for j, w in zip(joints[group].ravel(), weights[group].ravel()):
            if w:
                total[j] += float(w)
        keep = sorted(total, key=total.get, reverse=True)[:limit]
        values = np.array([total[j] for j in keep])
        joints[group] = 0
        weights[group] = 0
        joints[group, :len(keep)] = keep
        weights[group, :len(keep)] = values / values.sum()
        changed += 1
    return changed


def primitives(doc, blob):
    views, accessors = doc["bufferViews"], doc["accessors"]
    buffers = [glbcheck._decode_data_uri(b["uri"], "skin")[0] if "uri" in b else blob
               for b in doc["buffers"]]

    def read(i):
        if "sparse" in accessors[i]:
            return None  # Dense base data alone cannot identify a seam.
        return glbcheck._read_accessor_array(i, accessors, views, buffers)

    for m, mesh in enumerate(doc["meshes"]):
        for n, p in enumerate(mesh["primitives"]):
            attrs = p["attributes"]
            mode = p.get("mode", 4)
            if mode not in (4, 5, 6):
                continue
            positions = read(attrs["POSITION"])
            if positions is None:
                continue
            indices = read(p["indices"]) if "indices" in p else np.arange(len(positions))
            if indices is None:
                continue
            faces = glbcheck._triangle_indices(mode, indices)
            # Morph targets can move coincident points apart intentionally.
            if "JOINTS_0" not in attrs or p.get("targets"):
                yield (m, n), attrs, positions, faces, None, None
                continue
            count = sum(key.startswith("JOINTS_") for key in attrs)
            joints = np.hstack([read(attrs[f"JOINTS_{i}"]) for i in range(count)])
            weights = []
            for i in range(count):
                w = read(attrs[f"WEIGHTS_{i}"])
                weights.append(w if w.dtype.kind == "f" else w / np.iinfo(w.dtype).max)
            weights = np.hstack(weights).astype("<f4", copy=False)
            yield (m, n), attrs, positions, faces, joints, weights


def stitch(doc, blob):
    """Append corrected skin streams only. Preserve all original geometry and indices."""
    views, accessors = doc["bufferViews"], doc["accessors"]
    extra = bytearray()

    def append(array, kind):
        views.append(dict(buffer=0, byteOffset=len(blob) + len(extra), byteLength=array.nbytes, target=34962))
        extra.extend(array.tobytes())
        accessors.append(dict(bufferView=len(views)-1, componentType=kind, count=len(array), type="VEC4"))
        return len(accessors)-1

    changed = 0
    for _, attrs, positions, faces, joints, weights in primitives(doc, blob):
        if joints is None:
            continue
        groups = reconcile(positions, faces, joints, weights)
        if groups:
            changed += groups
            for i in range(joints.shape[1] // 4):
                cols = slice(i*4, i*4+4)
                attrs[f"JOINTS_{i}"] = append(joints[:, cols], 5121 if joints.itemsize == 1 else 5123)
                attrs[f"WEIGHTS_{i}"] = append(weights[:, cols], 5126)
    return blob + extra, changed


def signature(path):
    """Identify individual surfaces and seam conflicts, even when totals cancel."""
    doc, blob, _ = glbcheck._parse_glb_container(path)
    geometry, conflicts = {}, set()
    for key, _, positions, faces, joints, weights in primitives(doc, blob):
        geometry[key] = (sha256(positions.tobytes()).digest(), sha256(faces.tobytes()).digest())
        if joints is not None:
            for group in split_weight_groups(positions, faces, joints, weights):
                conflicts.add((key, tuple(sorted(group))))
    return geometry, conflicts


def check_output(source, original, path, dest, strict):
    """Retarget may inherit boundaries but must never split the bound surface."""
    from mesh_quality import quality_codes

    def compare(report):
        before = original["geometry"]["topology"]
        after = report["geometry"]["topology"]
        src, old_conflicts = signature(source)
        dst, conflicts = signature(path)
        new_conflicts = len(conflicts - old_conflicts)
        delta = {k: after[k] - before[k] for k in ("open_edges", "components", "nonmanifold_edges")}
        report["retarget_topology"] = dict(
            strict=strict, input=before, delta=delta, geometry_unchanged=src == dst,
            input_split_weight_groups=len(old_conflicts), output_split_weight_groups=len(conflicts),
            new_split_weight_groups=new_conflicts)
        # Keep all other quality gates for flaws the input did not have, and require closed surfaces on request.
        codes = glbcheck.new_flaws(report, before) - {"MESH_TORN", "MESH_NONMANIFOLD"}
        if strict:
            codes.update(quality_codes(after, report["geometry"]["triangles"], strict=True))
        if delta["open_edges"] > 0 or delta["components"] > 0 or src != dst or new_conflicts:
            codes.add("MESH_TORN")
        if delta["nonmanifold_edges"] > 0 or after["max_edge_incidence"] > before["max_edge_incidence"]:
            codes.add("MESH_NONMANIFOLD")
        return codes

    glbcheck.glbcheck({"input": str(path), "require_skin": True, "require_animation": True},
                      dest, Path, None, topology_check=compare)

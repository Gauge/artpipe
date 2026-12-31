"""Inverted-hull outline part: a separate mesh, node and unlit material per source material.

The hull reuses the source skin, joints, weights and morph position deltas by accessor, so
expressions move it with the face. COLOR_0 holds the width factor in [0,1]; the shell is
already pushed out by hull_width * COLOR_0 along the author's welded normals, so it works without a shader.
Triangles inside mouth bags, nostrils and similar openings are left out, since they draw hooks through them.
"""
import numpy as np

from .geometry import read, unit

CAVITY_REACH = .1  # Ray length as a share of the material's bounding-box diagonal on that mesh.
CAVITY_CONE = 35  # Degrees between the normal and the six outer rays.
CAVITY_DROP = .5  # Hull triangles whose mean cavity share reaches this are left out.


def welded_normals(points, normals):
    _, weld = np.unique(points, axis=0, return_inverse=True)
    weld = weld.ravel()
    pooled = np.zeros((weld.max() + 1, 3))
    np.add.at(pooled, weld, normals)
    return unit(pooled, np.zeros_like(pooled))[weld]


def surface_points(doc, data, mesh, material_index):
    """Vertices, triangle centres and edge midpoints of the material's triangles in a mesh."""
    points = []
    for prim in mesh["primitives"]:
        if prim.get("mode", 4) != 4 or prim.get("material") != material_index:
            continue
        p = read(doc, data, prim["attributes"]["POSITION"]).astype(float)
        idx = read(doc, data, prim["indices"]) if "indices" in prim else np.arange(len(p) - len(p) % 3)
        tri = p[idx.reshape(-1, 3)]
        points += [p, tri.mean(1), (tri + np.roll(tri, -1, axis=1)).reshape(-1, 3) / 2]
    return np.concatenate(points)


def cavity(points, normals, obstacles, reach):
    """Per-vertex share in [0,1] of a cone of rays along the welded normal that meet obstacles within reach.

    Mouth bags, nostrils, ear folds, eye sockets and closed slits face back into their own surface.
    Their hull shows through the opening as dark hooks, at any width. Open skin, even in a crease, sees out.
    Rays march outward and count a hit where a surface sample lies closer than half the distance
    travelled, which the vertex's own surface cannot do unless it folds back within that distance.
    """
    from scipy.spatial import cKDTree
    welded, weld = np.unique(points, axis=0, return_inverse=True)
    weld = weld.ravel()
    n = np.zeros((len(welded), 3))
    np.add.at(n, weld, normals)
    n = unit(n, np.zeros_like(n))
    side = unit(np.cross(n, np.where(np.abs(n[:, :1]) < .9, [[1., 0, 0]], [[0, 1., 0]])), n)
    other = np.cross(n, side)
    tilt = np.radians(CAVITY_CONE)
    rays = [n] + [np.cos(tilt) * n + np.sin(tilt) * (np.cos(t) * side + np.sin(t) * other)
                  for t in np.linspace(0, 2 * np.pi, 6, endpoint=False)]
    tree = cKDTree(obstacles)
    hits = np.zeros((len(welded), len(rays)), bool)
    for j, ray in enumerate(rays):
        for d in reach * np.geomspace(.02, 1, 14):
            gap, _ = tree.query(welded + ray * d)
            hits[:, j] |= gap < .5 * d
    return hits.mean(1)[weld]


def owners(doc, mesh_index):
    """Yield (node index, parent list) for every node in the active scene that uses the mesh."""
    scene = doc["scenes"][doc.get("scene", 0)]
    pending = [(i, scene["nodes"]) for i in scene["nodes"]]
    while pending:
        idx, siblings = pending.pop()
        node = doc["nodes"][idx]
        pending.extend((c, node["children"]) for c in node.get("children", []))
        if node.get("mesh") == mesh_index:
            yield idx, siblings


def build(asset, name, material_index, width, color, factor, previous, creases=True):
    """Create, rebuild, detach or reattach the hull for one material. Returns the hull record or None.

    There is one hull mesh per source mesh and one hull node per source node, as siblings.
    A detached hull keeps its node, mesh and material indices so turning it back on reuses them.
    With creases, triangles that face back into the material's own surface are left out (see cavity).
    """
    doc, buf = asset.doc, asset.buf
    record = dict(previous, detached=False) if previous else None
    if not width:
        if not record:
            return None
        for node in record["nodes"]:
            for parent in [n for n in doc["nodes"] if node in n.get("children", [])]:
                parent["children"].remove(node)
            for scene in doc["scenes"]:
                if node in scene["nodes"]:
                    scene["nodes"].remove(node)
        return dict(record, detached=True)

    def store(values, kind, target=34962):
        doc["accessors"].append(dict(bufferView=buf.append(values.tobytes(), target),
                                     count=len(values), componentType=kind,
                                     type={1: "SCALAR", 3: "VEC3", 4: "VEC4"}[values.shape[1] if values.ndim > 1 else 1]))
        return len(doc["accessors"]) - 1

    hull_meshes = set(record["meshes"].values()) if record else set()
    built = {}
    for mi, mesh in enumerate(doc["meshes"]):
        if mi in hull_meshes:
            continue
        prims = []
        obstacles = None
        for prim in mesh["primitives"]:
            if prim.get("material") != material_index:
                continue
            attrs = prim["attributes"]
            p = read(doc, buf.data, attrs["POSITION"]).astype(float)
            # The author's normals, so proxy or smoothing edits leave the hull unchanged.
            basis = prim.get("extras", {}).get("artpipeNormals", {}).get("base", attrs["NORMAL"])
            n = read(doc, buf.data, basis).astype(float)
            f = factor(prim) if factor else np.ones(len(p))
            idx = read(doc, buf.data, prim["indices"]) if "indices" in prim else np.arange(len(p))
            tris = idx.reshape(-1, 3)
            if creases:
                if obstacles is None:
                    obstacles = surface_points(doc, buf.data, mesh, material_index)
                reach = CAVITY_REACH * np.linalg.norm(obstacles.max(0) - obstacles.min(0))
                inside = cavity(p, n, obstacles, reach)
                # Even a thin shell draws an opening's inner contour, so leave those triangles out.
                tris = tris[inside[tris].mean(1) < CAVITY_DROP]
                if not len(tris):
                    continue
            shell = (p + welded_normals(p, n) * (width * f)[:, None]).astype("<f4")
            flipped = tris[:, [0, 2, 1]].ravel().astype("<u4")
            out = {"POSITION": store(shell, 5126), "NORMAL": basis,
                   "COLOR_0": store(np.column_stack([f, f, f, np.ones_like(f)]).astype("<f4"), 5126)}
            doc["accessors"][out["POSITION"]].update(min=shell.min(0).tolist(), max=shell.max(0).tolist())
            for key in attrs:
                if key.startswith(("JOINTS_", "WEIGHTS_")):
                    out[key] = attrs[key]
            hull = dict(attributes=out, indices=store(flipped, 5125, 34963))
            if prim.get("targets"):
                hull["targets"] = [{"POSITION": t["POSITION"]} for t in prim["targets"]]
            prims.append(hull)
        if prims:
            built[mi] = dict(name=f"{mesh.get('name', name)} outline", primitives=prims)
            for key in ("weights",):
                if key in mesh:
                    built[mi][key] = list(mesh[key])
            if "targetNames" in mesh.get("extras", {}):
                built[mi]["extras"] = dict(targetNames=list(mesh["extras"]["targetNames"]))
    if not built:
        raise ValueError(f"No primitives use {name}")
    ink = dict(name=f"{name} outline", pbrMetallicRoughness=dict(baseColorFactor=[*color, 1], metallicFactor=0),
               extensions={"KHR_materials_unlit": {}}, extras={"artpipeOutlineOf": name})
    asset.use("KHR_materials_unlit")
    if record:
        doc["materials"][record["material"]] = ink
    else:
        doc["materials"].append(ink)
        record = dict(material=len(doc["materials"]) - 1, meshes={}, owners={}, nodes=[], detached=False)
    attached = {c for n in doc["nodes"] for c in n.get("children", [])} | {c for sc in doc["scenes"] for c in sc["nodes"]}
    for mi, mesh in built.items():
        for prim in mesh["primitives"]:
            prim["material"] = record["material"]
        if str(mi) in record["meshes"]:
            doc["meshes"][record["meshes"][str(mi)]] = mesh
        else:
            doc["meshes"].append(mesh)
            record["meshes"][str(mi)] = len(doc["meshes"]) - 1
        hull_index = record["meshes"][str(mi)]
        for idx, siblings in list(owners(doc, mi)):
            if str(idx) in record["owners"]:
                if record["owners"][str(idx)] not in attached:
                    siblings.append(record["owners"][str(idx)])
                continue
            node = doc["nodes"][idx]
            copy = {k: node[k] for k in ("skin", "translation", "rotation", "scale", "matrix") if k in node}
            doc["nodes"].append(dict(copy, name=f"{node.get('name', name)} outline", mesh=hull_index))
            record["owners"][str(idx)] = len(doc["nodes"]) - 1
            siblings.append(len(doc["nodes"]) - 1)
    record["nodes"] = sorted(record["owners"].values())
    return record

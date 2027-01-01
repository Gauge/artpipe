"""Quad extraction and export for carved.py. Coordinates are workbench millimetres."""
import numpy as np
from scipy import ndimage, sparse

from spatial import GLBuffer
from workbench.inside.mesh_topology import closed_edges
from workbench.sight import to_glb


def sample(field, grid_points):
    return ndimage.map_coordinates(field, grid_points.T, order=1, prefilter=False, mode="nearest")


def rim(values, offset):
    return tuple(slice(i, n - (1 - i)) for i, n in zip(offset, values.shape))


def cube_rules():
    """Find single-corner repairs for ambiguous faces or disconnected cell fans."""
    corners = np.array(list(np.ndindex(2, 2, 2)), dtype=np.int32)
    graph = [np.flatnonzero(np.abs(corners - at).sum(1) == 1) for at in corners]
    sides = [np.flatnonzero(corners[:, axis] == side) for axis, side in np.ndindex(3, 2)]

    def pieces(vertices):
        unvisited = set(np.flatnonzero(vertices))
        count = 0
        while unvisited:
            todo = [unvisited.pop()]
            count += 1
            while todo:
                found = unvisited.intersection(graph[todo.pop()])
                unvisited.difference_update(found)
                todo.extend(found)
        return max(0, count - 1)

    def issues(code):
        inside = (code & (1 << np.arange(8))) != 0
        face = inside[sides]
        diagonal = (face[:, 0] == face[:, 3]) & (face[:, 1] == face[:, 2]) & (face[:, 0] != face[:, 1])
        return int(diagonal.sum()) + pieces(inside) + pieces(~inside)

    score = np.array([issues(n) for n in range(256)])
    after = score[np.arange(256)[:, None] ^ (1 << np.arange(8))]
    choices = (after == after.min(1)[:, None]) & (score[:, None] > 0)
    return corners, score > 0, choices


def resolve_cells(field, step):
    """Resolve sub-cell sign ambiguity before building a single quad fan per cell."""
    offsets, bad, choices = cube_rules()
    repaired, largest = 0, 0.
    for _ in range(12):
        flags = field < 0
        code = sum(flags[rim(flags, offset)].astype(np.uint8) << int(i)
                   for i, offset in enumerate(offsets))
        suspect = np.column_stack(np.nonzero(bad[code]))
        if not len(suspect):
            return repaired, largest
        candidates = suspect[:, None, :] + offsets
        values = field[tuple(np.moveaxis(candidates, -1, 0))]
        preference = np.where(choices[code[tuple(suspect.T)]], abs(values), np.inf)
        sites = np.unique(candidates[np.arange(len(suspect)), preference.argmin(1)], axis=0)
        chosen = tuple(sites.T)
        before = field[chosen]
        if np.abs(before).max() > .8 * step:
            break
        field[chosen] = -np.sign(before) * np.minimum(abs(before), .15 * step)
        repaired += len(sites)
        largest = max(largest, float(np.abs(field[chosen] - before).max()))
    raise ValueError("unresolved sub-cell topology; use a smaller step or increase smoothing")


def surface_nets(field):
    """One vertex per crossing cell and one quad per sign-changing grid edge."""
    inside = field < 0
    cell_shape = np.asarray(field.shape) - 1
    count = sum(inside[rim(inside, offset)].astype(np.uint8)
                for offset in np.ndindex(2, 2, 2))
    cell = np.nonzero((count > 0) & (count < 8))
    if not len(cell[0]):
        raise ValueError("constraints leave no surface")
    origin = np.column_stack(cell).astype(np.int32)
    vertex = np.zeros(origin.shape, np.float32)
    crossings = np.zeros(len(origin), np.uint8)
    index = np.full(cell_shape, -1, np.int32)
    index[cell] = np.arange(len(origin), dtype=np.int32)
    faces = []
    for axis in range(3):
        b, c = (axis + 1) % 3, (axis + 2) % 3
        axis_step = np.eye(3, dtype=np.int32)[axis]
        for i, j in np.ndindex(2, 2):
            offset = np.zeros(3, np.int32)
            offset[b], offset[c] = i, j
            a = field[tuple((origin + offset).T)]
            d = field[tuple((origin + offset + axis_step).T)]
            changes = (a < 0) != (d < 0)
            vertex[changes] += offset + (a[changes] / (a[changes] - d[changes]))[:, None] * axis_step
            crossings += changes

        base, end = [slice(1, -1)] * 3, [slice(1, -1)] * 3
        base[axis], end[axis] = slice(None, -1), slice(1, None)
        enter = inside[tuple(base)]
        edge = np.column_stack(np.nonzero(enter != inside[tuple(end)]))
        edge[:, [b, c]] += 1
        step_b = np.eye(3, dtype=np.int32)[b]
        step_c = np.eye(3, dtype=np.int32)[c]
        ring = [edge - step_b - step_c, edge - step_c, edge, edge - step_b]
        quad = np.column_stack([index[tuple(at.T)] for at in ring])
        reverse = ~inside[tuple(edge.T)]
        quad[reverse] = quad[reverse, ::-1]
        faces.append(quad)
    return origin, origin + vertex / crossings[:, None], np.concatenate(faces)


def edge_topology(faces, count):
    try:
        return closed_edges(faces, count)
    except ValueError as error:
        raise ValueError(f"{error}; use a smaller step or increase smoothing") from error


def triangulate(points, quads):
    a, b, c, d = points[quads].transpose(1, 0, 2)
    # Split on the diagonal with the better worst triangle area.
    quality = lambda u, v: np.linalg.norm(np.cross(u, v), axis=-1)
    ac = np.minimum(quality(b - a, c - a), quality(c - a, d - a))
    bd = np.minimum(quality(b - a, d - a), quality(c - b, d - b))
    q = np.where((ac >= bd)[:, None], quads, np.roll(quads, -1, axis=1))
    return q[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)


def extract(field, low, step):
    # A barely positive offset avoids exact zero corners on measured planes.
    field += step * 1e-5
    repaired, largest = resolve_cells(field, step)
    anchor, pos, quads = surface_nets(field)
    edges, neighbours = edge_topology(quads, len(pos))
    start, end = np.concatenate((edges, edges[:, ::-1])).T
    links = sparse.csr_matrix((np.ones(len(start)), (start, end)), shape=(len(pos), len(pos)))
    degree = np.asarray(links.sum(axis=1))
    delta = np.eye(3) * .15

    # Relax along the common surface, then project back to its zero set.
    # Keep the vertices in their own cells to limit collapse across thin walls.
    for _ in range(3):
        moved = pos + .45 * (links @ pos / degree - pos)
        move = np.array([sample(field, moved + v) - sample(field, moved - v) for v in delta]).T / .3
        offset = sample(field, moved)[:, None] * move / np.maximum((move * move).sum(1)[:, None], 1e-10)
        pos = np.clip(moved - offset, anchor + .005, anchor + .995)
    points = pos * step + low
    triangles = triangulate(points, quads)
    stats = mesh_stats(points, quads, triangles, edges, step)
    stats.update(sub_cell_sign_edits=repaired, max_field_edit_mm=largest)
    return points, quads, triangles, edges, neighbours, stats


def mesh_stats(points, quads, triangles, edges, step):
    """Measure a validated quad mesh and reject collapsed faces or reversed solids."""
    tri = points[triangles] - points.mean(0)
    a, b, c = tri.transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    volume = float(np.einsum("ij,ij->", a, normal) / 6)
    area = np.linalg.norm(normal, axis=1) / 2
    if volume <= 0 or area.min() <= step ** 2 * 1e-7:
        raise ValueError("degenerate surface; use a smaller step or increase smoothing")
    lengths = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    links = sparse.coo_matrix((np.ones(len(edges), bool), tuple(edges.T)), shape=(len(points), len(points)))
    components = sparse.csgraph.connected_components(links, directed=False, return_labels=False)
    return {"vertices": len(points), "quads": len(quads), "components": int(components),
            "volume_mm3": volume, "edge_mm_p05_p50_p95": np.percentile(lengths, [5, 50, 95]).tolist(),
            "watertight_oriented": True}


def corner_normals(points, quads, triangles, edges, neighbours, sharp_faces):
    """Smooth across ordinary edges. Split normals only at tagged, high-dihedral edges."""
    p = points[triangles]
    normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    face = normal.reshape(-1, 2, 3).sum(1)
    unit = face / np.maximum(np.linalg.norm(face, axis=1)[:, None], 1e-12)
    a, b = neighbours.T
    sharp = (sharp_faces[a] | sharp_faces[b]) & ((unit[a] * unit[b]).sum(1) < np.cos(np.radians(35)))
    if not sharp.any():
        index = triangles
        vertex = np.zeros_like(points)
        np.add.at(vertex, index.ravel(), np.repeat(normal, 3, axis=0))
        return vertex / np.maximum(np.linalg.norm(vertex, axis=1)[:, None], 1e-12), index, edges[sharp]

    # Treat a corner on each connected smooth face fan as one export vertex.
    n = np.arange(4 * len(quads)).reshape(-1, 4)
    corner_rows = []
    for end in edges[~sharp].T:
        left, right = neighbours[~sharp].T
        corner_rows.append((n[left, (quads[left] == end[:, None]).argmax(1)],
                            n[right, (quads[right] == end[:, None]).argmax(1)]))
    l, r = np.concatenate(corner_rows, axis=1)
    graph = sparse.coo_matrix((np.ones(len(l), bool), (l, r)), shape=(n.size, n.size))
    count, normals = sparse.csgraph.connected_components(graph, directed=False)
    local = (triangles[:, :, None] == np.repeat(quads, 2, axis=0)[:, None, :]).argmax(2)
    index = normals.reshape(-1, 4)[np.arange(len(triangles))[:, None] // 2, local]
    vertex = np.zeros((count, 3))
    np.add.at(vertex, index.ravel(), np.repeat(normal, 3, axis=0))
    return vertex / np.maximum(np.linalg.norm(vertex, axis=1)[:, None], 1e-12), index, edges[sharp]


def write_mesh(folder, name, points, quads, triangles, normal, normal_index):
    with (folder / "mesh.obj").open("w", encoding="utf-8") as obj:
        obj.write("# Workbench millimetres, Z up\n")
        obj.write(f"o {name}\ns 1\n")
        np.savetxt(obj, points, fmt="v %.7f %.7f %.7f")
        np.savetxt(obj, normal, fmt="vn %.7f %.7f %.7f")
        # Map the quad's corners to the same normal fan used by its triangles.
        tid = triangles.reshape(-1, 6)
        corner = (quads[..., None] == tid[:, None]).argmax(2)
        inds = np.take_along_axis(normal_index.reshape(-1, 6), corner, axis=1)
        for verts, norms in zip(quads + 1, inds + 1):
            obj.write("f " + " ".join(f"{v}//{n}" for v, n in zip(verts, norms)) + "\n")

    pairs, indices = np.unique(np.stack((triangles, normal_index), -1).reshape(-1, 2), axis=0, return_inverse=True)
    p = to_glb(points[pairs[:, 0]]).astype("<f4")
    n = (1000 * to_glb(normal[pairs[:, 1]])).astype("<f4")
    buffer = GLBuffer()
    accessors = []
    for array, kind, code, target in [(p, "VEC3", 5126, 34962), (n, "VEC3", 5126, 34962),
                                       (indices.astype("<u4"), "SCALAR", 5125, 34963)]:
        accessors.append({"bufferView": buffer.append(array.tobytes(), target), "componentType": code,
                          "type": kind, "count": len(array)})
    accessors[0].update(min=p.min(0).tolist(), max=p.max(0).tolist())
    mesh = {"name": name, "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2, "material": 0}]}
    material = {"pbrMetallicRoughness": {"baseColorFactor": [.36, .36, .36, 1.], "metallicFactor": 0.,
                                         "roughnessFactor": .7}}
    buffer.write(folder / "mesh.glb", {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
                                       "nodes": [{"mesh": 0, "name": name}], "meshes": [mesh],
                                       "materials": [material], "accessors": accessors})

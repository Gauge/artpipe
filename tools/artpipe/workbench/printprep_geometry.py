"""Mesh diagnostics and distance certificates for print preparation, in millimetres."""

import manifold3d as mf
import numpy as np
import trimesh
from trimesh.ray.ray_pyembree import RayMeshIntersector

from workbench.inside.mesh_intersections import CROSSING, OVERLAP, intersections as triangle_intersections
from workbench.posed import Model
from workbench.sight import from_glb
from workbench.triangle_tree import (
    ROUNDING_MM, TriangleTree, inside, nearest, njit, triangle_distance_squared,
)


EPS = ROUNDING_MM
VOLUME_EPS = 1e-8
RAY_EPS = 1e-5


def load_glb(path, height):
    model = Model(path)
    if not model.parts:
        raise ValueError("the GLB has no named triangle meshes")
    if any("sparse" in row for row in model.doc.get("accessors", [])):
        raise ValueError("expand sparse accessors before printing")
    if len(model.doc.get("scenes", [])) > 1:
        raise ValueError("export one GLB scene at a time")
    if any("skin" in node for node in model.nodes) or any(
        prim.get("mode", 4) != 4 or "targets" in prim
        for mesh in model.doc.get("meshes", []) for prim in mesh["primitives"]
    ):
        raise ValueError("freeze skins and morphs and triangulate the GLB before printing")
    points_by_name = {name: from_glb(points) for name, (points, _) in model.parts.items()}
    used = [points_by_name[name][np.unique(faces)] for name, (_, faces) in model.parts.items()]
    lo = np.min([points.min(0) for points in used], axis=0)
    hi = np.max([points.max(0) for points in used], axis=0)
    if not np.isfinite([lo, hi]).all() or hi[2] <= lo[2]:
        raise ValueError("the GLB needs finite vertices and positive height along glTF Y")
    origin = np.r_[((lo + hi) / 2)[:2], lo[2]] if height is not None else np.zeros(3)
    scale = height / (hi[2] - lo[2]) if height is not None else 1.0
    meshes = {}
    welds = {}
    for name, (_, faces) in model.parts.items():
        mesh = trimesh.Trimesh((points_by_name[name] - origin) * scale, faces, process=False)
        mesh.remove_unreferenced_vertices()
        before = len(mesh.vertices)
        # Rejoin coincident position indices split by texture and normal seams.
        mesh.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=8)
        welds[name] = before - len(mesh.vertices)
        meshes[name] = mesh
    return meshes, {
        "source_height_mm": float(hi[2] - lo[2]), "target_height_mm": float(hi[2] - lo[2]) if height is None else height,
        "source_translation_mm_before_scaling": (-origin).tolist(), "scale": scale,
        "welded_vertices": welds, "weld_rounding_mm": 1e-8,
    }


def from_solid(solid):
    raw = solid.to_mesh64()
    return trimesh.Trimesh(raw.vert_properties[:, :3], raw.tri_verts, process=False)


def to_solid(mesh, label):
    vertices = np.array(mesh.vertices, dtype=np.float64, order="C", copy=True)
    faces = np.array(mesh.faces, dtype=np.uint64, order="C", copy=True)
    return check_solid(mf.Manifold(mf.Mesh64(vertices, faces)), label)


def check_solid(solid, label):
    if solid.status() != mf.Error.NoError or solid.is_empty() or solid.volume() <= VOLUME_EPS:
        raise ValueError(f"{label} does not form a closed solid with positive volume ({solid.status()})")
    return solid


def union(solids):
    return mf.Manifold.batch_boolean(list(solids), mf.OpType.Add)


def significant(solid):
    if solid.status() != mf.Error.NoError:
        raise ValueError(f"Manifold boolean failed ({solid.status()})")
    return not solid.is_empty() and solid.volume() > VOLUME_EPS


def shell_meshes(mesh):
    return list(mesh.split(only_watertight=False, repair=False))


def topology(mesh):
    counts = np.bincount(mesh.edges_unique_inverse)
    edges = mesh.edges_unique[counts == 1]
    groups = trimesh.graph.connected_components(edges, min_len=2)
    if len(edges):
        degrees = np.bincount(edges.ravel(), minlength=len(mesh.vertices))
        loops = sum(bool(np.all(degrees[group] == 2)) for group in groups)
        diameter = [float(np.max(np.linalg.norm(
            mesh.vertices[group][:, None] - mesh.vertices[group][None, :], axis=2,
        ))) if len(group) <= 4 else None for group in groups]
    else:
        loops, diameter = 0, []
    shells = shell_meshes(mesh)
    return {
        "triangles": len(mesh.faces),
        "open_edges": int(len(edges)), "simple_boundary_loops": loops,
        "boundary_diameters_mm": diameter,
        "nonmanifold_edges": int((counts > 2).sum()),
        "degenerate_faces": int((mesh.area_faces <= 1e-15).sum()),
        "duplicate_faces": int((~mesh.unique_faces()).sum()),
        "winding_conflicts": int(winding_conflicts(mesh)),
        "edge_connected_shells": len(shells),
        "negative_volume_shells": sum(bool(s.is_watertight and s.volume < 0) for s in shells),
        "shells": [{"triangles": len(s.faces), "closed": bool(s.is_watertight),
                    "signed_volume_mm3": float(s.volume) if s.is_watertight else None,
                    "bounds_mm": s.bounds.tolist()} for s in shells],
    }


def winding_conflicts(mesh):
    a = mesh.faces[mesh.face_adjacency[:, 0]]
    b = mesh.faces[mesh.face_adjacency[:, 1]]
    ab = np.roll(a, -1, axis=1)
    bb = np.roll(b, -1, axis=1)
    same_directed_edge = (a[:, :, None] == b[:, None, :]) & (ab[:, :, None] == bb[:, None, :])
    return np.count_nonzero(same_directed_edge.any(axis=(1, 2)))


def intersections(meshes):
    names = list(meshes)
    mesh = trimesh.util.concatenate(list(meshes.values()))
    triangles = mesh.triangles
    owners = np.repeat(np.arange(len(names)), [len(mesh.faces) for mesh in meshes.values()])
    low, high = triangles.min(axis=1), triangles.max(axis=1)
    counts = {}
    for i, j, kind in triangle_intersections(triangles, mesh.faces, EPS, touches=True):
        a, b = int(owners[i]), int(owners[j])
        row = counts.setdefault((a, b), {"parts": [names[a], names[b]], "crossings": 0,
                                        "touches": 0, "surface_overlaps": 0, "locations_mm": [], "examples": []})
        key = "crossings" if kind == CROSSING else "touches"
        row[key] += 1
        row["surface_overlaps"] += kind == OVERLAP
        at = ((np.maximum(low[i], low[j]) + np.minimum(high[i], high[j])) / 2).tolist()
        if len(row["locations_mm"]) < 8:
            row["locations_mm"].append(at)
        if row[key] <= 8:
            row["examples"].append({"kind": "crossing" if kind == CROSSING else "contact", "at_mm": at})
    return list(counts.values())


def sample_faces(mesh, limit=90000):
    """Centres of thin and large triangles, followed by deterministic area coverage."""
    count = len(mesh.faces)
    if count <= limit:
        ids = np.arange(count)
    else:
        ids = np.unique(np.r_[np.linspace(0, count - 1, limit // 3, dtype=int),
                              np.argsort(-mesh.area_faces, kind="stable")[:limit // 3],
                              np.argsort(mesh.area_faces, kind="stable")[:limit // 3]])
    centres = mesh.triangles_center[ids]
    # Probe near each corner of selected larger faces as well as their centres.
    large = ids[np.argsort(-mesh.area_faces[ids], kind="stable")[:limit // 6]]
    near = (0.7 * mesh.triangles[large] + 0.3 * mesh.triangles_center[large, None]).reshape(-1, 3)
    return np.vstack((centres, near)), np.r_[ids, large.repeat(3)]


def ray_features(mesh, minimum_wall, minimum_detail):
    origins, faces = sample_faces(mesh)
    ray = RayMeshIntersector(mesh)
    result = {}
    for label, sign, limit in [("walls", -1, minimum_wall), ("gaps", 1, minimum_detail)]:
        positive_areas = mesh.area_faces[faces] > 1e-15
        centres, ids = origins[positive_areas], faces[positive_areas]
        direction = mesh.face_normals[ids] * sign
        points, rays, other = ray.intersects_location(
            centres + RAY_EPS * direction, direction, multiple_hits=False,
        )
        distance = np.linalg.norm(centres[rays] - points, axis=1)
        opposed = (mesh.face_normals[other] * mesh.face_normals[ids[rays]]).sum(1) < -0.25
        hit = (other != ids[rays]) & opposed & (distance > 2 * RAY_EPS)
        valid = np.flatnonzero(hit)
        thin = valid[distance[valid] < limit]
        examples = thin[np.argsort(distance[thin], kind="stable")[:12]]
        row = {"threshold_mm": limit, "rays": len(ids), "opposing_hits": len(valid),
               "below_threshold_samples": len(thin),
               "minimum_sample_mm": float(distance[valid].min()) if len(valid) else None,
               "examples": [{"at_mm": centres[rays[i]].tolist(), "width_mm": float(distance[i])}
                            for i in examples]}
        if label == "walls":
            row["below_detail_width_samples"] = int((distance[valid] < minimum_detail).sum())
        result[label] = row
    return result


def creases(mesh, width):
    """Screen nearby sharp, aligned feature edges, without treating tessellation as detail."""
    edges = mesh.face_adjacency_edges[mesh.face_adjacency_angles >= np.radians(30)]
    if not len(edges):
        return {"sharp_edges": 0, "candidate_pairs": 0, "examples": []}
    segments = mesh.vertices[edges]
    vectors = segments[:, 1] - segments[:, 0]
    lengths = np.linalg.norm(vectors, axis=1)
    directions = vectors / np.maximum(lengths[:, None], EPS)
    centres = segments.mean(axis=1)
    bounds = np.column_stack((segments.min(1) - width, segments.max(1) + width))
    index = trimesh.util.bounds_tree(bounds)
    count, examples = 0, []
    for i, centre in enumerate(centres):
        for j in index.intersection(np.r_[centre, centre]):
            if i == j or lengths[j] < EPS or abs(directions[i] @ directions[j]) < 0.8:
                continue
            along = (centre - segments[j, 0]) @ directions[j]
            if not 0.10 * lengths[j] <= along <= 0.90 * lengths[j]:
                continue
            distance = np.linalg.norm(centre - segments[j, 0] - along * directions[j])
            if EPS < distance < width:
                count += 1
                if len(examples) < 12:
                    examples.append({"at_mm": centre.tolist(), "width_mm": float(distance)})
    return {"sharp_edges": len(edges), "candidate_pairs": count, "examples": examples}


@njit(cache=True)
def distance_bound(source, tree, limit, lower):
    """Bound distances on entire triangles with Lipschitz bounds and subdivision."""
    tolerance = 2 * EPS
    extreme = np.inf if lower else 0.
    certified = np.inf if lower else 0.
    stack = np.empty((48, 3, 3))
    depths = np.empty(48, dtype=np.int64)
    tree_stack = np.empty(64, dtype=np.int64)
    lower_bounds = np.empty(64)
    for initial in source:
        stack[0], depths[0], size = initial, 0, 1
        while size:
            size -= 1
            triangle, depth = stack[size].copy(), depths[size]
            a, b, c = triangle
            centre = (a + b + c) / 3
            squared, face, _ = nearest(centre, tree, tree_stack, lower_bounds)
            radius = max(np.linalg.norm(a - centre), np.linalg.norm(b - centre), np.linalg.norm(c - centre))
            distance = np.sqrt(squared)
            if lower:
                bound = distance - radius
                passed = bound >= limit - tolerance
                extreme = min(extreme, distance)
                fails = distance < limit - tolerance
            else:
                convex_bound = np.sqrt(max(
                    triangle_distance_squared(a, tree[0][face]),
                    triangle_distance_squared(b, tree[0][face]),
                    triangle_distance_squared(c, tree[0][face]),
                ))
                bound = min(distance + radius, convex_bound)
                passed = bound <= limit + tolerance
                extreme = max(extreme, distance)
                fails = distance > limit + tolerance
            if passed:
                certified = min(certified, bound) if lower else max(certified, bound)
                continue
            if fails:
                return 0, extreme, certified, centre
            if depth >= 36:
                return -1, extreme, certified, centre
            ab, bc, ca = np.linalg.norm(a-b), np.linalg.norm(b-c), np.linalg.norm(c-a)
            if bc >= ab and bc >= ca:
                a, b, c = b.copy(), c.copy(), a.copy()
            elif ca >= ab and ca >= bc:
                a, b, c = c.copy(), a.copy(), b.copy()
            middle = (a + b) * 0.5
            stack[size, 0], stack[size, 1], stack[size, 2] = a, middle, c
            stack[size + 1, 0], stack[size + 1, 1], stack[size + 1, 2] = middle, b, c
            depths[size], depths[size + 1] = depth + 1, depth + 1
            size += 2
    return 1, extreme, certified, np.zeros(3)


def bound_distance(source, target, limit, *, lower=False):
    # A shared indexed mesh is already a zero-distance certificate.
    if not lower and np.array_equal(source.faces, target.faces) and np.array_equal(source.vertices, target.vertices):
        return {"passed": True, "limit_mm": limit, "witness_mm": 0.0, "certified_bound_mm": 0.0}
    tree = TriangleTree(target, EPS)
    result, value, certified, point = distance_bound(
        np.ascontiguousarray(source.triangles), tree.data, limit, lower,
    )
    return {"passed": result == 1, "limit_mm": limit, "witness_mm": float(value),
            **({"certified_bound_mm": float(certified)} if result == 1 else {}),
            **({"uncertain": result == -1, "at_mm": point.tolist()} if result != 1 else {})}


def closed_components(solid, label):
    """Return connected materials, associating sealed inner skins with their outer bodies."""
    shells = solid.decompose()
    outer = [s for s in shells if s.volume() > VOLUME_EPS]
    voids = [s for s in shells if s.volume() < -VOLUME_EPS]
    if len(outer) + len(voids) != len(shells):
        raise ValueError(f"{label} contains zero-volume shells")
    for void in voids:
        mesh = from_solid(void)
        point = mesh.vertices[0]
        candidates = sorted(enumerate(outer), key=lambda pair: pair[1].volume())
        for i, candidate in candidates:
            b = np.asarray(candidate.bounding_box()).reshape(2, 3)
            if np.all(point > b[0]) and np.all(point < b[1]):
                if inside(point, TriangleTree(from_solid(candidate), EPS).data) == 1:
                    mesh.invert()
                    outer[i] = check_solid(candidate - to_solid(mesh, label), label)
                    break
        else:
            raise ValueError(f"{label} has an unassigned inside-out shell")
    return outer, len(voids)


def canonical(solid, label):
    """Check the geometry that survives serializing and rebuilding the mesh."""
    return to_solid(from_solid(solid), label)

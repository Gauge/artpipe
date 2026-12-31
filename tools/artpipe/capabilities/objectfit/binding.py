"""Bind solved cloth weights."""
import numpy as np
from mathutils.kdtree import KDTree


def tree(points):
    kd = KDTree(len(points))
    for i, point in enumerate(points):
        kd.insert(point, i)
    kd.balance()
    return kd


def world_points(obj):
    return [obj.matrix_world @ vertex.co for vertex in obj.data.vertices]


def blender_points(points):
    return points[:, [0, 2, 1]] * [1, -1, 1]


def bind_inpainted(obj, rig, solved):
    """Attach the welded surface solution to the import vertices by position."""
    points = world_points(obj)
    source = tree(blender_points(solved["points"]))
    nearest = [source.find(point) for point in points]
    if max(hit[2] for hit in nearest) > 1e-5:
        raise ValueError(f"The GLB import changed the solved garment coordinates for {obj.name}")
    phases = solved["weights"][[hit[1] for hit in nearest]]
    names = solved["names"].tolist()
    if not set(names) <= {bone.name for bone in rig.data.bones}:
        raise ValueError("The imported rig lost joint names used by the inpainted garment weights")
    obj.vertex_groups.clear()
    groups = [obj.vertex_groups.new(name=name) for name in names]
    for i, row in enumerate(phases):
        for j in np.flatnonzero(row):
            groups[j].add([i], float(row[j]), "REPLACE")
    world = obj.matrix_world.copy()
    obj.parent = rig
    obj.matrix_world = world
    obj.modifiers.new("Skin", "ARMATURE").object = rig


def precise_anchor(point, tree, points, faces, tolerance):
    """Recheck thin triangles in double precision after a float BVH miss."""
    for _, _, index, _ in tree.find_nearest_range(tuple(point), 32*tolerance):
        tri = faces[index]
        xyz = np.asarray([points[i] for i in tri], dtype=np.float64)
        uv, _, rank, _ = np.linalg.lstsq((xyz[1:]-xyz[0]).T, point-xyz[0], rcond=None)
        if rank != 2:
            continue
        weights = np.maximum(0., [1.-uv.sum(), *uv])
        weights /= weights.sum()
        if np.linalg.norm(weights @ xyz-point) <= tolerance:
            return tri, weights
    return None

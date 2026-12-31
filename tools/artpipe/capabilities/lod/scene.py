"""Static geometry only. Preserve the imported origin and scale at every switch."""
import json
from pathlib import Path
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.interpolate import poly_3d_calc

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from meshprep_scene import weld


def export(objects, path):
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    if "FINISHED" not in bpy.ops.export_scene.gltf(filepath=str(path), use_selection=True,
                                                   export_animations=False, export_apply=True):
        raise ValueError(f"GLB export failed for {path.name}")


SMALL = .04, .02  # loose pieces below this share of the model's size may vanish, up to this share of its surface
STRAY = .02  # how far the surface may move from where it was, as a share of the model


def collapsed(mesh, ratio):
    """A collapsed copy of the mesh. Small shells can fold flat, which leaves the same triangle twice."""
    obj = bpy.data.objects.new("Reduce", mesh)
    bpy.context.scene.collection.objects.link(obj)
    mod = obj.modifiers.new("Reduce", "DECIMATE")
    mod.ratio = ratio
    mod.use_collapse_triangulate = True
    small = bpy.data.meshes.new_from_object(obj.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(obj)
    bm = bmesh.new()
    bm.from_mesh(small)
    seen, twice = set(), []
    for face in bm.faces:
        key = frozenset(tuple(round(c, 6) for c in v.co) for v in face.verts)
        (twice.append(face) if key in seen else seen.add(key))
    if twice:
        bmesh.ops.delete(bm, geom=twice, context="FACES")
        bm.to_mesh(small)
    bm.free()
    return small


def spots(mesh, count=1000):
    """Points spread evenly over the surface of a mesh, at least one for each face."""
    mesh.calc_loop_triangles()
    corners = np.array([[mesh.vertices[i].co[:] for i in t.vertices] for t in mesh.loop_triangles])
    area = np.array([t.area for t in mesh.loop_triangles])
    many = np.ceil(area / max(area.sum(), 1e-30) * min(count, 40 + 4 * len(area))).astype(int)
    at, rng = np.repeat(np.arange(len(area)), many), np.random.default_rng(0)
    s, t = rng.random((2, len(at), 1))
    s, t = np.where(s + t > 1, 1 - s, s), np.where(s + t > 1, 1 - t, t)
    a, b, c = corners[at].transpose(1, 0, 2)
    return a + (b - a) * s + (c - a) * t


def tree(mesh):
    mesh.calc_loop_triangles()
    return BVHTree.FromPolygons([v.co for v in mesh.vertices], [t.vertices for t in mesh.loop_triangles])


def stray(points, near, reach):
    """Largest way from points of one surface to another surface, up to `reach`."""
    return max((hit[3] if (hit := near.find_nearest(Vector(p), reach))[0] else reach) for p in points)


def pieces(mesh):
    """One mesh for each connected piece."""
    obj = bpy.data.objects.new("Whole", mesh.copy())
    bpy.context.scene.collection.objects.link(obj)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.separate(type="LOOSE")
    bpy.ops.object.mode_set(mode="OBJECT")
    found = []
    for part in list(bpy.context.selected_objects):
        found += [part.data] if part.data.polygons else []
        bpy.data.objects.remove(part)
    return found


def fused(meshes):
    if len(meshes) == 1:
        return meshes[0]
    objects = [bpy.data.objects.new("Piece", m) for m in meshes]
    for obj in objects:
        bpy.context.scene.collection.objects.link(obj)
    with bpy.context.temp_override(active_object=objects[0], selected_editable_objects=objects):
        bpy.ops.object.join()
    mesh = objects[0].data
    bpy.data.objects.remove(objects[0])
    return mesh


def reduced(shells, ratio, size):
    """All pieces with fewer triangles. A piece that would leave its place opens the shape, so it keeps more of them.
    Returns the mesh and the largest way a surface moved as a share of the model."""
    kept, worst, spare = [], 0, SMALL[1] * sum(area for *_, area in shells)
    for shell, points, near, wide, area in shells:  # the smallest first
        share = ratio
        while True:
            small = collapsed(shell, share) if share < 1 else shell.copy()
            moved = max(stray(points, tree(small), size), stray(spots(small, 300), near, size)) if len(small.polygons) else size
            if moved <= STRAY * size or share >= 1:
                break
            if wide < SMALL[0] * size and area <= spare:
                small, spare = None, spare - area
                break
            share = min(1, share * 1.5)
        if small:
            kept.append(small)
            worst = max(worst, moved / size)
    return fused(kept or [shells[-1][0].copy()]), worst


def shading(mesh):
    """The normals of the source surface: its triangles as a tree, their corners and the normal at each corner."""
    mesh.calc_loop_triangles()
    at, normals = [v.co.copy() for v in mesh.vertices], [Vector(n.vector) for n in mesh.corner_normals]
    return tree(mesh), [([at[v] for v in t.vertices], [normals[i] for i in t.loops]) for t in mesh.loop_triangles]


INSIDE = [(a / 6, b / 6, (6 - a - b) / 6) for a in range(1, 5) for b in range(1, 6 - a)]  # places within a triangle


def shaded(mesh, source):
    """Take the normals from the source, well inside each face. Those a collapse leaves behind belong to other faces, so
    flat fronts would get a gradient. A face that lies mostly on a flat part of the source is flat to its corners, whatever
    bevel or moulding begins there. Hard edges stay hard and round forms round."""
    near, triangles = source

    def normal_at(point, face):
        place, _, hit, _ = near.find_nearest(point)
        corners, normals = triangles[hit]
        normal = sum((n * w for n, w in zip(normals, poly_3d_calc(corners, place))), Vector()).normalized()
        return normal if normal.dot(face.normal) > .3 else face.normal.copy()

    found, flat, meet = [None] * len(mesh.loops), set(), {}
    for face in mesh.polygons:
        face.use_smooth = True
        at = [mesh.vertices[v].co for v in face.vertices]
        seen = [normal_at(at[0] * a + at[1] * b + at[2] * c, face) for a, b, c in INSIDE]
        alike = max(([n for n in seen if n.dot(one) > .9999] for one in seen), key=len)  # within a degree
        level = sum(alike, Vector()).normalized() if len(alike) > len(seen) / 2 else None
        for i, place in zip(face.loop_indices, at):
            found[i] = level or normal_at(place.lerp(face.center, .3), face)
            if level:
                flat.add(i)
            meet.setdefault(mesh.loops[i].vertex_index, []).append(i)
    # Faces that nearly agree at a corner share one normal, or a round form would show its triangles. A flat one only
    # joins those that lie almost like it.
    even = [sum((found[k] for k in meet[loop.vertex_index] if found[k].dot(found[i]) > (.99 if i in flat else .85)), Vector()).normalized()
            for i, loop in enumerate(mesh.loops)]
    mesh.normals_split_custom_set(even)


def main(dest):
    job = json.loads((dest / "request.json").read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=job["input"], merge_vertices=True)
    parts = [obj for obj in bpy.context.scene.objects if obj.type == "MESH" and obj.data.polygons]
    keep = set(job.get("preserve_materials", []))
    reduce = [part for part in parts if not any(m and m.name in keep for m in part.data.materials)]
    if not reduce or keep - {m.name for part in parts for m in part.data.materials if m}:
        raise ValueError("Match imported material names and leave some geometry to reduce")
    looks = {part: shading(part.data) for part in reduce}
    for mesh in {part.data for part in reduce}:
        weld(mesh, max((v.co - mesh.vertices[0].co).length for v in mesh.vertices))
    # Use the meshprep collapse operation only. Remeshing or normalizing
    # each level independently would lose UVs or move the pivot.
    whole = {part: part.data for part in reduce}
    corners = [part.matrix_world @ Vector(c) for part in parts for c in part.bound_box]
    span = max(max(c[i] for c in corners) - min(c[i] for c in corners) for i in range(3))
    shells, moved = {}, []
    for part, mesh in whole.items():
        scale = max(part.matrix_world.to_scale())
        found = [(piece, spots(piece), tree(piece), float(max(np.ptp([v.co[:] for v in piece.vertices], axis=0))),
                  sum(p.area for p in piece.polygons)) for piece in pieces(mesh)]
        shells[part] = sorted(found, key=lambda row: row[3]), span / max(scale, 1e-12)
    for i, (ratio, _) in enumerate(job["levels"], 1):
        worst = 0
        for part in reduce:
            part.data, far = reduced(shells[part][0], ratio, shells[part][1])
            shaded(part.data, looks[part])
            worst = max(worst, far)
        moved.append(round(float(worst), 5))
        export(parts, dest / f"lod{i}.glb")
        for part, mesh in whole.items():
            part.data = mesh
    (dest / "moved.json").write_text(json.dumps(moved))


if __name__ == "__main__":
    main(Path(sys.argv[sys.argv.index("--") + 1]))

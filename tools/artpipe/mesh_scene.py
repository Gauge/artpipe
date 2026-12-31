"""CPU conditioning of a TRELLIS decode before material generation. Run by Blender."""
import json
from pathlib import Path
import sys

import bpy
import bmesh
import numpy as np
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).parent))
from mesh_quality import (collapsed_islands, dense_decode, exterior, face_target, flake_vertices,
                          mesh_volume, quality_codes, regression_codes, top_patch, topology_summary, volume_warning)


def triangles(mesh):
    xyz = np.empty((len(mesh.vertices), 3), np.float32)
    mesh.vertices.foreach_get("co", xyz.ravel())
    faces = np.empty((len(mesh.loop_triangles), 3), np.int32)
    mesh.loop_triangles.foreach_get("vertices", faces.ravel())
    return xyz, faces


def audit(mesh, stage, allow_open, check_overlap=False):
    pos, faces = triangles(mesh)
    topo = topology_summary(pos, faces)
    codes = quality_codes(topo, len(faces), allow_open, strict=True)
    if check_overlap:
        tree = BVHTree.FromPolygons(pos, faces, all_triangles=True)
        overlaps = sum(1 for a, b in tree.overlap(tree)
                       if a < b and not set(faces[a]).intersection(faces[b]))
        topo["intersection_pairs"] = overlaps
        if overlaps > max(1, len(faces) * .001):
            codes.append("MESH_INTERSECTION")
    return {**({"top_patch": top_patch(pos[:, 2])} if stage == "decoded" else {}),
            "stage": stage, "vertices": len(pos), "triangles": len(faces),
            "bbox_size": np.ptp(pos, axis=0).tolist() if len(pos) else [0, 0, 0],
            "topology": topo, "codes": codes}


def orient(mesh):
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def remove_vertices(mesh, indices):
    if indices:
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.verts[i] for i in indices], context="VERTS")
        bm.to_mesh(mesh)
        bm.free()
        mesh.update()


def remove_collapsed_islands(mesh):
    indices = collapsed_islands(*triangles(mesh))
    remove_vertices(mesh, indices)
    return len(indices) // 3


def filling(pos, faces, cells):
    """Sample vertices and face centres, closing the same physical gaps at either pitch."""
    pitch = float(np.ptp(pos, axis=0).max()) / cells
    origin = pos.min(axis=0) - 4 * pitch
    grid = (pos - origin) / pitch
    wall = np.zeros(np.ceil(grid.max(axis=0)).astype(int) + 5, bool)
    wall[tuple(grid.round().astype(np.int32).T)] = True
    for i in range(0, len(faces), 250_000):
        centers = grid[faces[i:i+250_000]].mean(axis=1)
        wall[tuple(centers.round().astype(np.int32).T)] = True
    radius = cells // 256
    band = wall.copy() if radius > 1 else None
    for _ in range(radius):
        for axis in range(3):
            wall |= np.roll(wall, 1, axis) | np.roll(wall, -1, axis)
    filled = ~exterior(wall)
    for _ in range(radius):
        for axis in range(3):
            filled &= np.roll(filled, 1, axis) & np.roll(filled, -1, axis)
    if band is not None:
        filled |= band
    return filled, origin, pitch


def solid_shell(obj, cells, raw):
    """Seal dense dual-grid cracks and remove interior debris before OpenVDB."""
    pos, faces = raw if raw is not None else triangles(obj.data)
    reference = None
    if cells == 512:
        coarse, _, pitch = filling(pos, faces, 256)
        reference = float(coarse.sum() * pitch**3)
        del coarse
    filled, origin, pitch = filling(pos, faces, cells)
    # Build only exposed quads. Cyclic axes give the positive face winding.
    quads = []
    strides = np.array(filled.strides)
    for axis in range(3):
        delta = np.diff(filled.astype(np.int8), axis=axis)
        u, v = strides[(axis+1) % 3], strides[(axis+2) % 3]
        for sign in (-1, 1):
            corners = strides @ np.array(np.nonzero(delta == sign)) + strides[axis]
            face = corners[:, None] + [0, u, u+v, v]
            quads.append(face if sign == -1 else face[:, ::-1])
    ids, indices = np.unique(np.concatenate(quads).ravel(), return_inverse=True)
    coords = np.stack(np.unravel_index(ids, filled.shape), axis=1)
    mesh = bpy.data.meshes.new("Solid")
    mesh.from_pydata((origin + (coords - .5) * pitch).tolist(), [], indices.reshape(-1, 4).tolist())
    mesh.update()
    obj.data = mesh
    bpy.context.view_layer.update()
    return reference, pitch


def repair(obj, cells, raw=None):
    reference, pitch = solid_shell(obj, cells, raw)
    mesh = obj.data
    mesh.remesh_voxel_size = max(obj.dimensions) / cells
    mesh.use_remesh_preserve_volume = False
    mesh.use_remesh_fix_poles = False
    if "FINISHED" not in bpy.ops.object.voxel_remesh():
        raise ValueError("Voxel remesh failed")
    if cells == 512:
        # Finer sampling loses half the old voxel band. Restore part of
        # that thickness before smoothing, without dilating by a whole cell.
        offset = obj.modifiers.new("Shell thickness", "DISPLACE")
        offset.strength = mesh.remesh_voxel_size * .375
        offset.mid_level = 0.
        bpy.ops.object.modifier_apply(modifier=offset.name)
    smooth = obj.modifiers.new("Smooth voxel seams", "SMOOTH")
    smooth.iterations = 6
    smooth.factor = .65
    bpy.ops.object.modifier_apply(modifier=smooth.name)
    tri = obj.modifiers.new("Triangles", "TRIANGULATE")
    bpy.ops.object.modifier_apply(modifier=tri.name)
    orient(mesh)
    if cells == 512:
        ids, count = flake_vertices(*triangles(mesh), pitch)
        remove_vertices(mesh, ids)
        return {"repair_cells": cells, "removed_flakes": count, "volume_256": reference}
    return {}


def main(dest):
    job = json.loads((dest / "surface.json").read_text())
    target = face_target(job)
    cells = 512 if job.get("resolution") == 1024 else 256
    allow_open = job.get("allow_open", False)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=True)
    path = dest / "decoded.glb"
    # 47 of 48 saved decodes needed solid repair. For dense solids do it
    # even when a full audit might have found a clean surface. Intentional
    # openings still need the original import and weld unless remesh is forced.
    dense = path.stat().st_size > 96 * 1024**2 and (not allow_open or job.get("remesh"))
    if dense:
        obj = bpy.data.objects.new("Surface", bpy.data.meshes.new("Empty"))
        bpy.context.collection.objects.link(obj)
    else:
        bpy.ops.import_scene.gltf(filepath=str(path))
        obj, = (o for o in bpy.context.scene.objects if o.type == "MESH")
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    stages = []
    details = {}

    def record(name, previous=None, removed=0):
        report = audit(obj.data, name, allow_open,
                       name != "decoded" and len(obj.data.polygons) <= 100_000)
        if name == "repair":
            report.update(details)
        if previous:
            report["codes"].extend(regression_codes(previous, report))
        if removed:
            report["removed_collapsed_islands"] = removed
        if name == "reduce" and report["triangles"] >= previous["triangles"]:
            report["codes"].append("MESH_NO_REDUCTION")
        report["ok"] = not report["codes"]
        print(report, flush=True)
        stages.append(report)
        (dest / "stages.json").write_text(json.dumps(stages, indent=2))
        return report

    if dense:
        # Use the same solid repair grid before import. Without a raw topology
        # audit, apply the strictest fragmentation limit to the first surface.
        raw = dense_decode(path)
        stages.append({"stage": "dense_decode", "top_patch": top_patch(raw[0][:, 2]),
                       "vertices": len(raw[0]), "triangles": len(raw[1]),
                       "bbox_size": np.ptp(raw[0], axis=0).tolist(), "topology": {}, "ok": False,
                       "codes": [], "note": "Dense decode sampled directly into the solid repair grid"})
        details = repair(obj, cells, raw)
        del raw
        clean = record("repair", stages[0])
    else:
        record("decoded")
        orient(obj.data)
        clean = record("weld_orient")
        if "MESH_EMPTY" in clean["codes"]:
            return
        if job.get("remesh") or (not allow_open and not clean["ok"]):
            before = obj.data
            details = repair(obj, cells)
            repaired = record("repair", clean)
            if not repaired["ok"] and clean["ok"]:
                obj.data = before
                details = {}
            else:
                clean = repaired
    if not clean["ok"]:
        return

    while clean["triangles"] > target:
        before = obj.data
        obj.data = before.copy()
        dec = obj.modifiers.new("Quadric collapse", "DECIMATE")
        dec.ratio = max(target / clean["triangles"], .125)
        dec.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=dec.name)
        reduced = record("reduce", clean, remove_collapsed_islands(obj.data))
        if not reduced["ok"]:
            obj.data = before
            break
        clean = reduced
    if details:
        volume = abs(mesh_volume(*triangles(obj.data)))
        clean.update(details, volume=volume)
        areas = np.empty(len(obj.data.polygons), np.float32)
        obj.data.polygons.foreach_get("area", areas)
        if warning := volume_warning(volume, details["volume_256"], areas.sum(), max(obj.dimensions) / cells):
            clean["warning"] = warning
        (dest / "stages.json").write_text(json.dumps(stages, indent=2))
    bpy.ops.object.shade_smooth()
    bpy.ops.export_scene.gltf(filepath=str(dest / "surface.glb"), export_format="GLB",
                              use_selection=True, export_materials="NONE", export_animations=False)


main(Path(sys.argv[sys.argv.index("--") + 1]))

"""Bind in the rest pose before masking donor geometry."""
import json
from pathlib import Path
import sys

import bmesh
import bpy
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rig_scene import transfer


def tree(obj):
    return BVHTree.FromPolygons([obj.matrix_world @ v.co for v in obj.data.vertices],
                                [p.vertices[:] for p in obj.data.polygons])


def separate(body, garments, clearance):
    """Move cloth along outward donor normals, in world metres, before transferring weights."""
    donor = tree(body)
    changes = []
    for obj in garments:
        if obj.data.shape_keys:
            raise ValueError("Apply clearance before creating garment morphs")
        obj.data = obj.data.copy()
        inv = obj.matrix_world.inverted()
        before = len(donor.overlap(tree(obj)))
        peak, count = 0., 0
        for v in obj.data.vertices:
            point = obj.matrix_world @ v.co
            hit, normal, _, _ = donor.find_nearest(point)
            if hit is None or not normal.length:
                raise ValueError("Expected a donor with nondegenerate faces")
            shift = clearance - (point - hit).dot(normal)
            if shift > 0:
                v.co = inv @ (point + shift * normal)
                peak = max(peak, shift)
                count += 1
        obj.data.update()
        changes.append(dict(name=obj.name, moved=count, max_shift_m=peak,
                            intersections_before=before, intersections_after=len(donor.overlap(tree(obj)))))
    return changes


def mask(body, garments, distance):
    if distance is None:
        return 0
    mesh = body.data
    surface = tree(body)
    remove = set()
    for cloth in garments:
        cover = tree(cloth)
        remove.update(i for i, _ in surface.overlap(cover))
        if distance:
            remove.update(p.index for p in mesh.polygons
                          if cover.find_nearest(body.matrix_world @ p.center, distance)[0] is not None)
    if len(remove) == len(mesh.polygons):
        raise ValueError("Mask covers the entire donor. Check rest alignment and mask_distance")
    if remove:
        body.data = mesh.copy()
        bm = bmesh.new()
        bm.from_mesh(body.data)
        bm.faces.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.faces[i] for i in remove], context="FACES")
        bm.to_mesh(body.data)
        bm.free()
    return len(remove)


def bind(obj, body, rig, limit, *, rows=None):
    obj.data = obj.data.copy()
    world = obj.matrix_world.copy()
    obj.parent = rig
    obj.matrix_world = world
    bpy.context.view_layer.update()
    if rows is None:
        rows = [[] for _ in obj.data.vertices]
        transfer(body, obj, rows, limit)
    obj.vertex_groups.clear()
    groups = {b.name: obj.vertex_groups.new(name=b.name) for b in rig.data.bones}
    for i, row in enumerate(rows):
        total = sum(w for w, name in row if name in groups)
        if not total:
            raise ValueError(f"No transferred weights on {obj.name} vertex {i}")
        for weight, name in row:
            if name in groups:
                groups[name].add([i], weight / total, "REPLACE")
    obj.modifiers.new("Skin", "ARMATURE").object = rig


def main(dest):
    job = json.loads((dest / "request.json").read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=job["input"])
    scene = bpy.context.scene
    original = set(scene.objects)
    donors = [o for o in original if o.type == "MESH" and o.find_armature()
              and ("body" not in job or o.name == job["body"])]
    if len(donors) != 1:
        raise ValueError("Select one skinned mesh by name with body")
    body = donors[0]
    rig = body.find_armature()
    bpy.ops.import_scene.gltf(filepath=job["garment"])
    garments = [o for o in scene.objects if o not in original and o.type == "MESH" and o.data.polygons]
    if not garments:
        raise ValueError("Expected a garment with faces")
    changes = separate(body, garments, job["clearance"]) if "clearance" in job else None
    for obj in garments:
        bind(obj, body, rig, job["max_influences"])
    shapes = None
    if job.get("transfer_morphs"):
        from deformation_scene import transfer_shapes
        shapes = transfer_shapes(body, garments, job["transfer_morphs"])
    removed = mask(body, garments, job.get("mask_distance"))
    report = {"donor": body.name, "garments": [o.name for o in garments], "masked_faces": removed,
              "vertices": sum(len(o.data.vertices) for o in garments)}
    if changes:
        report["clearance"] = changes
    if shapes:
        report["morph_transfer"] = shapes
    (dest / "fit.json").write_text(json.dumps(report))
    bpy.ops.export_scene.gltf(filepath=str(dest / "fitted.glb"), export_format="GLB",
                              export_all_influences=True, export_attributes=True,
                              export_animations=bool(job.get("clips")), export_force_sampling=False)  # clips keep their keys


if __name__ == "__main__":
    main(Path(sys.argv[sys.argv.index("--") + 1]))

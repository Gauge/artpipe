"""Cut a static model into separate objects that stay in place."""
import json
from pathlib import Path
import sys

import bmesh
import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from meshprep_scene import weld


def separate(obj, kind):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.mesh.separate(type=kind)
    return [o for o in bpy.context.selected_objects if o.type == "MESH" and o.data.polygons]


def join(objects):
    if len(objects) > 1:
        bpy.ops.object.select_all(action="DESELECT")
        for obj in objects:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = objects[0]
        bpy.ops.object.join()
    return objects[0]


def half(obj, point, normal, cap, name):
    piece = obj.copy()
    piece.data = obj.data.copy()
    bpy.context.scene.collection.objects.link(piece)
    bm = bmesh.new()
    bm.from_mesh(piece.data)
    cut = bmesh.ops.bisect_plane(bm, geom=list(bm.verts) + list(bm.edges) + list(bm.faces), plane_co=point,
                                 plane_no=normal, clear_outer=True)["geom_cut"]
    if cap:
        edges = [e for e in cut if isinstance(e, bmesh.types.BMEdge) and e.is_boundary]
        if edges:
            bmesh.ops.triangle_fill(bm, edges=edges, use_beauty=True, normal=normal)
    bm.to_mesh(piece.data)
    bm.free()
    piece.name = name
    return piece


def area(obj):
    return max(obj.dimensions) if obj.data.polygons else 0


def main(dest):
    job = json.loads((dest / "request.json").read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=job["input"], merge_vertices=True)
    parts = [o for o in bpy.context.scene.objects if o.type == "MESH" and o.data.polygons]
    if not parts:
        raise ValueError("The model has no faces")
    for obj in parts:
        obj.data = obj.data.copy()
        obj.data.transform(obj.matrix_world)
        if obj.matrix_world.is_negative:
            obj.data.flip_normals()
        obj.parent = None
        obj.matrix_world.identity()
    if job["by"] == "plane":
        solid = join(parts)
        weld(solid.data, max(solid.dimensions))
        points = [v.co for v in solid.data.vertices]
        # glTF x, y up, z toward the viewer are Blender x, z, -y
        axis = {"x": Vector((1, 0, 0)), "y": Vector((0, 0, 1)), "z": Vector((0, -1, 0))}[job["axis"]]
        ends = [f(p.dot(axis) for p in points) for f in (min, max)]
        at = axis * (ends[0] + (ends[1] - ends[0]) * job["at"])
        parts = [half(solid, at, axis, job["cap"], "Low"), half(solid, at, -axis, job["cap"], "High")]
        if not all(p.data.polygons for p in parts):
            raise ValueError("The cut leaves one side empty. Move at")
    elif job["by"] == "material":
        groups = {}
        for obj in [p for part in parts for p in separate(part, "MATERIAL")]:
            slot = obj.data.materials[0] if obj.data.materials else None
            groups.setdefault(slot.name if slot else "NoMaterial", []).append(obj)
        parts = []
        for name, group in groups.items():
            parts.append(join(group))
            parts[-1].name = name
    else:
        for obj in parts:
            weld(obj.data, max(obj.dimensions))
        parts = [p for part in parts for p in separate(part, "LOOSE")]
        bpy.context.view_layer.update()
        parts.sort(key=area, reverse=True)
        if len(parts) > job["max_parts"]:
            keep = job["max_parts"] - 1
            parts = parts[:keep] + [join(parts[keep:])]
        for obj in parts:  # free the final names before giving them out
            obj.name = "splitting"
        for i, obj in enumerate(parts):
            obj.name = f"Part_{i:02}"
    bpy.context.view_layer.update()
    if job["by"] == "material":
        parts.sort(key=area, reverse=True)
    rows = []
    for i, obj in enumerate(parts):
        obj.data.name = obj.name
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        leaf = f"pieces/{i:02}.glb"
        bpy.ops.export_scene.gltf(filepath=str(dest / leaf), use_selection=True, export_animations=False)
        rows.append(dict(name=obj.name, file=leaf))
    for obj in bpy.context.scene.objects:
        obj.select_set(obj in parts)
    bpy.ops.export_scene.gltf(filepath=str(dest / "parts.glb"), use_selection=True, export_animations=False)
    (dest / "parts.json").write_text(json.dumps({"parts": rows}))


if __name__ == "__main__":
    main(Path(sys.argv[sys.argv.index("--") + 1]))

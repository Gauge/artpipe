"""Blender mesh operations shared by LOD and named-part delivery."""
import bmesh
import bpy


def collapsed(mesh, ratio, weights=None):
    """A collapsed copy of the mesh. Small shells can fold flat, which leaves the same triangle twice."""
    obj = bpy.data.objects.new("Reduce", mesh)
    bpy.context.scene.collection.objects.link(obj)
    mod = obj.modifiers.new("Reduce", "DECIMATE")
    mod.ratio = ratio
    mod.use_collapse_triangulate = True
    if weights is not None:
        group = obj.vertex_groups.new(name="Reduce first")
        for weight in sorted(set(weights.values())):
            group.add([i for i, w in weights.items() if w == weight], weight, "REPLACE")
        mod.vertex_group = group.name
        mod.vertex_group_factor = 8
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

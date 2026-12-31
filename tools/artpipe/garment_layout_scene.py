"""Blender side of garment_layout.py: flatten the pieces of a garment with little stretch."""
import sys

import bpy
import numpy as np


def main(dest):
    z = np.load(f"{dest}/sheet.npz"); p, q, label = z["p"], z["q"], z["label"]; bpy.ops.wm.read_factory_settings(use_empty=True)
    me = bpy.data.meshes.new("g"); me.from_pydata(p.tolist(), [], q.tolist()); me.update(); o = bpy.data.objects.new("g", me)
    bpy.context.scene.collection.objects.link(o); bpy.context.view_layer.objects.active = o; o.select_set(True)
    if len(me.polygons) != len(q): raise SystemExit("Blender dropped faces")
    side = {}
    for f in me.polygons:
        for k in f.edge_keys: side.setdefault(k, []).append(int(label[f.index]))
    extra = {tuple(sorted(map(int, e))) for e in z["seams"]}
    for e in me.edges: e.use_seam = e.key in extra or len(set(side[e.key])) > 1
    me.uv_layers.new(name="UVMap"); bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.unwrap(method="MINIMUM_STRETCH", iterations=60, margin=.01, fill_holes=True); bpy.ops.object.mode_set(mode="OBJECT")
    uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers[0].data.foreach_get("uv", uv); order = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", order)
    if not np.array_equal(order.reshape(-1, 4), q): raise SystemExit("Blender changed the order of the corners")
    np.save(f"{dest}/flat.npy", uv.reshape(-1, 4, 2))


main(sys.argv[sys.argv.index("--") + 1])

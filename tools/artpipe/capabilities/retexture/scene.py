"""Blender: a new UV layout for triangles given as arrays. The mesh itself is only read."""
import json
from pathlib import Path
import sys

import bpy
import numpy as np

dest = Path(sys.argv[sys.argv.index("--") + 1])
job = json.loads((dest / "unwrap.json").read_text())
data = np.load(dest / "unwrap_in.npz", allow_pickle=False)
verts, tris = data["verts"], data["tris"]
mesh = bpy.data.meshes.new("unwrap")
mesh.vertices.add(len(verts))
mesh.vertices.foreach_set("co", verts.astype(np.float32).ravel())
mesh.loops.add(tris.size)
mesh.loops.foreach_set("vertex_index", tris.astype(np.int32).ravel())
mesh.polygons.add(len(tris))
mesh.polygons.foreach_set("loop_start", np.arange(0, tris.size, 3, dtype=np.int32))
mesh.update(calc_edges=True)
mesh.uv_layers.new(name="UVMap")
obj = bpy.data.objects.new("unwrap", mesh)
bpy.context.scene.collection.objects.link(obj)
bpy.ops.object.select_all(action="DESELECT")       # the startup cube would be packed along
bpy.context.view_layer.objects.active = obj
obj.select_set(True)
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
if "FINISHED" not in bpy.ops.uv.smart_project(angle_limit=np.radians(job["angle"]), island_margin=job["margin"],
                                              margin_method="FRACTION"):
    raise ValueError("Smart UV project failed")
bpy.ops.object.mode_set(mode="OBJECT")
uv = np.empty(tris.size * 2, np.float32)
mesh.uv_layers[0].data.foreach_get("uv", uv)
if len(mesh.polygons) != len(tris):
    raise ValueError("Blender dropped faces")
np.save(dest / "unwrap_out.npy", uv.reshape(-1, 3, 2))

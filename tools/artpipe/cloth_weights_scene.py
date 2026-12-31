"""Blender side of dress_weights.py: read the meshes and weights of a figure, write new weights into a copy."""
import json
import sys

import bpy
import numpy as np
from mathutils import Vector


def points(o):
    a = np.empty(len(o.data.vertices) * 3, np.float32); o.data.vertices.foreach_get("co", a)
    m = np.array(o.matrix_world); return a.reshape(-1, 3).astype(float) @ m[:3, :3].T + m[:3, 3]


def triangles(o):
    o.data.calc_loop_triangles(); a = np.empty(len(o.data.loop_triangles) * 3, np.int32); o.data.loop_triangles.foreach_get("vertices", a)
    return a.reshape(-1, 3)


def main(dest, mode, blend, names, out=""):
    data = f"{dest}/{'figure' if mode == 'read' else 'weights'}.npz"
    bpy.ops.wm.open_mainfile(filepath=blend, load_ui=False, use_scripts=False)
    want = json.loads(names); objects = {n: bpy.data.objects.get(n) for n in want}
    missing = [n for n, o in objects.items() if o is None or o.type != "MESH"]
    if missing: raise SystemExit(f"No mesh named {', '.join(missing)}. The file has {', '.join(o.name for o in bpy.data.objects if o.type == 'MESH')}")
    rig = objects[want[0]].find_armature()
    if rig is None: raise SystemExit(f"{want[0]} hangs on no skeleton")
    bones = [b.name for b in rig.data.bones if b.use_deform]; at = {b: i for i, b in enumerate(bones)}
    if mode == "read":
        up = [rig.data.bones[b].parent for b in bones]
        out = {"bones": np.array(bones), "parents": np.array([at.get(b.name, -1) if b else -1 for b in up]), "heads": np.array([rig.matrix_world @ rig.data.bones[b].head_local for b in bones]),
               "tails": np.array([rig.matrix_world @ rig.data.bones[b].tail_local for b in bones])}
        for n, o in objects.items():
            w = np.zeros((len(o.data.vertices), len(bones)), np.float32); name = {g.index: at.get(g.name) for g in o.vertex_groups}
            for v in o.data.vertices:
                for g in v.groups:
                    if name.get(g.group) is not None: w[v.index, name[g.group]] = g.weight
            out |= {f"{n}.p": points(o), f"{n}.t": triangles(o), f"{n}.w": w}
        np.savez(data, **out); return
    new = np.load(data)
    if "new_bones" in new:                          # chains for loose cloth: name, parent, head, tail
        bpy.context.view_layer.objects.active = rig; bpy.ops.object.mode_set(mode="EDIT"); back = rig.matrix_world.inverted()
        for n, up, h, t in zip(new["new_bones"], new["new_parents"], new["new_heads"], new["new_tails"]):
            b = rig.data.edit_bones.new(str(n)); b.head, b.tail = back @ Vector(h), back @ Vector(t); b.parent = rig.data.edit_bones[str(up)]; b.use_connect = False
        bpy.ops.object.mode_set(mode="OBJECT"); at |= {str(n): len(bones) + i for i, n in enumerate(new["new_bones"])}; bones += [str(n) for n in new["new_bones"]]
    for n, o in objects.items():
        if f"{n}.w" not in new: continue
        w = new[f"{n}.w"]
        for g in [g for g in o.vertex_groups if g.name in at]: o.vertex_groups.remove(g)
        for b in np.flatnonzero(w.any(0)):
            g = o.vertex_groups.new(name=bones[b])
            for i in np.flatnonzero(w[:, b] > 1e-5).tolist(): g.add([i], float(w[i, b]), "REPLACE")
        if o.find_armature() is None: o.modifiers.new("Skeleton", "ARMATURE").object = rig
    bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)


main(*sys.argv[sys.argv.index("--") + 1:])

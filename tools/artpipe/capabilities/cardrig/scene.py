"""Blender rigid, one-bone skinning of front-facing textured cards."""
import json
import math
from pathlib import Path
import sys

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rig_scene import armature, select


def skeleton(job):
    if "rig" in job:
        bpy.ops.import_scene.gltf(filepath=job["rig"], disable_bone_shape=True)
        rigs = [obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"]
        if len(rigs) != 1:
            raise ValueError("expected one armature in the GLB")
        rig = rigs[0]
        if "keys" not in job:
            return rig
    else:
        rig = armature(job["template"], 1)
    for name, frame, x, y, z in job["keys"]:
        bone = rig.pose.bones[name]
        bone.rotation_mode = "XYZ"
        bone.rotation_euler = tuple(map(math.radians, (x, y, z)))
        bone.keyframe_insert(data_path="rotation_euler", frame=frame)
    rig.animation_data.action.name = "Action"
    return rig


def bind(spec, texture, rig):
    if spec["bone"] not in rig.data.bones:
        raise ValueError(f"missing bone {spec['bone']}")
    x, y, z = spec["center"]
    w, h = spec["size"]
    mesh = bpy.data.meshes.new(texture.stem)
    uv = [(0, 0), (1, 0), (1, 1), (0, 1)]
    mesh.from_pydata([(x + (u-.5)*w, y, z + (v-.5)*h) for u, v in uv], [], [(0, 1, 2, 3)])
    layer = mesh.uv_layers.new()
    for i, point in enumerate(uv):
        layer.data[i].uv = point
    card = bpy.data.objects.new(texture.stem, mesh)
    bpy.context.collection.objects.link(card)
    card.parent = rig
    card.matrix_parent_inverse = rig.matrix_world.inverted()
    card.vertex_groups.new(name=spec["bone"]).add(range(4), 1, "REPLACE")
    card.modifiers.new("Skin", "ARMATURE").object = rig
    mat = bpy.data.materials.new(texture.stem)
    mat.use_nodes = True
    mat.surface_render_method = "BLENDED"
    tree = mat.node_tree
    shader = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    tex = tree.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(texture))
    tex.extension = "EXTEND"                    # a stroke at one border does not return at the other
    tree.links.new(tex.outputs["Color"], shader.inputs["Base Color"])
    tree.links.new(tex.outputs["Alpha"], shader.inputs["Alpha"])
    mesh.materials.append(mat)
    return card


def main(dest):
    job = json.loads((dest / "bind.json").read_text())
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=True)
    scene = bpy.context.scene
    scene.render.fps = job["fps"]
    scene.frame_start = 0
    rig = skeleton(job)
    if "keys" in job:
        scene.frame_end = max(k[1] for k in job["keys"])
    scene.frame_set(0)
    cards = [bind(c, dest / f"card-{i}.png", rig) for i, c in enumerate(job["cards"])]
    select(rig, *cards)
    bpy.ops.export_scene.gltf(filepath=str(dest / "cards.glb"), use_selection=True,
                              export_animations=True, export_format="GLB", export_frame_range="keys" in job)


if __name__ == "__main__":
    main(Path(sys.argv[-1]))

"""Blender background export and fresh-scene reimport. No rendering or project files."""
import json
import math
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mesh_physical


def scene(fps):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.fps = max(1, round(fps))
    sc.render.fps_base = sc.render.fps / fps
    if not math.isclose(sc.render.fps / sc.render.fps_base, fps, rel_tol=1e-6):
        raise ValueError("Frame rate outside Blender's representable range")
    sc.frame_start = sc.frame_end = 0
    sc.frame_set(0)
    return sc


def sequence(sc, frames, faces):
    """Use one key per sample, weighted only at its own timestamp."""
    # Y-up glTF to Z-up Blender.
    coords = np.ascontiguousarray(frames[:, :, [0, 2, 1]], dtype=np.float32)
    coords[:, :, 1] *= -1
    mesh = bpy.data.meshes.new("sequence")
    mesh.from_pydata(coords[0].tolist(), [], faces.tolist())
    obj = bpy.data.objects.new("sequence", mesh)
    sc.collection.objects.link(obj)
    obj.shape_key_add(name="Basis")
    for i in range(1, len(coords)):
        key = obj.shape_key_add(name=f"sample_{i}", from_mix=False)
        key.data.foreach_set("co", coords[i].ravel())
        for frame in (i-1, i, i+1):
            key.value = float(frame == i)
            key.keyframe_insert("value", frame=frame)
    sc.frame_end = len(coords)-1
    sc.frame_set(0)


def evaluated(sc, frame, *, triangles=False):
    """Collect evaluated world vertices, including skin and cache deformation."""
    sc.frame_set(frame)
    graph = bpy.context.evaluated_depsgraph_get()
    points, faces, offset = [], [], 0
    for obj in sc.objects:
        if obj.type != "MESH":
            continue
        item = obj.evaluated_get(graph)
        mesh = item.data
        xyz = np.empty((len(mesh.vertices), 3), dtype=np.float32)
        mesh.vertices.foreach_get("co", xyz.ravel())
        matrix = np.asarray(item.matrix_world)
        points.append(xyz @ matrix[:3, :3].T + matrix[:3, 3])
        if triangles:
            mesh.calc_loop_triangles()
            tri = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
            mesh.loop_triangles.foreach_get("vertices", tri.ravel())
            faces.append(tri + offset)
            offset += len(xyz)
    if not points or not any(len(p) for p in points) or not all(np.isfinite(p).all() for p in points):
        raise ValueError("No finite mesh to compare after import")
    return np.vstack(points), np.vstack(faces) if triangles else None


def yup(points):
    return points[:, [0, 2, 1]] * [1, 1, -1]


def surface(mat):
    """Values visible to the Blender reader, including links instead of default socket values."""
    if mat.node_tree:
        for node in mat.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                return {key: "linked" if node.inputs[key].is_linked else
                        list(node.inputs[key].default_value) if key == "Base Color" else node.inputs[key].default_value
                        for key in ("Base Color", "Metallic", "Roughness", "Alpha")}
    return {"diffuse": list(mat.diffuse_color)}


def facts(sc, fmt):
    points, faces = evaluated(sc, sc.frame_start, triangles=fmt == "stl")
    extra = {}
    if fmt == "stl":
        if not len(faces):
            raise ValueError("No triangles after STL import")
        extra["physical"] = mesh_physical.inspect(points, faces)
        points /= 1000
    xyz = yup(points)
    bounds = dict(min=xyz.min(axis=0).tolist(), max=xyz.max(axis=0).tolist(),
                  size=np.ptp(xyz, axis=0).tolist())
    fps = sc.render.fps / sc.render.fps_base
    clips = [dict(name=a.name, duration_s=(a.frame_range[1]-a.frame_range[0])/fps)
             for a in bpy.data.actions]
    if not clips and sc.frame_end > sc.frame_start:
        clips = [dict(name="timeline", duration_s=(sc.frame_end-sc.frame_start)/fps)]
    meshes = {o.data for o in sc.objects if o.type == "MESH"}
    materials = {mat for mesh in meshes for mat in mesh.materials if mat}
    images = {node.image for m in materials if m.node_tree for node in m.node_tree.nodes
              if node.type == "TEX_IMAGE" and node.image}
    if clips:
        # Per-axis signed ranges catch changes to position, scale and orientation over time.
        extra["motion_bounds_m"] = []
        for frame in (sc.frame_start, (sc.frame_start + sc.frame_end)//2, sc.frame_end):
            pos = yup(evaluated(sc, frame)[0])
            extra["motion_bounds_m"].append([pos.min(axis=0).tolist(), pos.max(axis=0).tolist()])
    return dict(bounds_m=bounds, vertices=len(xyz), expected_file_up="+Z" if fmt in ("stl", "usd", "usdz") else "+Y",
                clips=clips, frame_range=[sc.frame_start, sc.frame_end], fps=fps, extensions=[],
                skins=sum(o.type == "ARMATURE" for o in sc.objects),
                morphs=sorted(k.name for m in meshes if m.shape_keys for k in list(m.shape_keys.key_blocks)[1:]),
                materials=sorted(m.name for m in materials), images=sum(bool(im.size[0]) for im in images),
                surfaces={m.name: surface(m) for m in materials},
                vertex_colors=any(m.color_attributes for m in meshes), **extra)


def export(sc, fmt, path, job):
    path.parent.mkdir(parents=True, exist_ok=True)
    animated = sc.frame_end > sc.frame_start
    sc.frame_set(sc.frame_start)
    if fmt == "abc":
        result = bpy.ops.wm.alembic_export(filepath=str(path), start=sc.frame_start, end=sc.frame_end,
                                          as_background_job=False, init_scene_frame_range=False,
                                          face_sets=True, vcolors=True)
    elif fmt in ("usd", "usdz"):
        result = bpy.ops.wm.usd_export(filepath=str(path), export_animation=animated,
                                       export_shapekeys="frames" not in job, export_materials=True,
                                       relative_paths=True, generate_preview_surface=True)
    elif fmt == "fbx":
        result = bpy.ops.export_scene.fbx(filepath=str(path), axis_forward="-Z", axis_up="Y",
                                          add_leaf_bones=False, bake_anim=animated,
                                          bake_anim_use_all_actions=False, bake_anim_use_nla_strips=False,
                                          use_mesh_modifiers=False, path_mode="COPY", embed_textures=True)
    elif fmt == "stl":
        prop = bpy.ops.wm.stl_export.get_rna_type().properties["global_scale"]
        if not prop.hard_min <= 1000*job["scale"] <= prop.hard_max:
            raise ValueError("stl_scale outside Blender's STL exporter range")
        result = bpy.ops.wm.stl_export(filepath=str(path), global_scale=1000*job["scale"],
                                       forward_axis="Y", up_axis="Z")
    if "FINISHED" not in result or not path.is_file():
        raise ValueError(f"Failed to export {fmt}")


def load(sc, fmt, path):
    if fmt == "abc":
        status = bpy.ops.wm.alembic_import(filepath=path, as_background_job=False, set_frame_range=True)
    elif fmt in ("usd", "usdz"):
        status = bpy.ops.wm.usd_import(filepath=path, set_frame_range=True, import_textures_mode="IMPORT_PACK")
    elif fmt == "fbx":
        status = bpy.ops.import_scene.fbx(filepath=path, use_image_search=False, anim_offset=0)
    elif fmt == "stl":
        status = bpy.ops.wm.stl_import(filepath=path, forward_axis="Y", up_axis="Z")
    else:
        # Otherwise Blender creates an extra sphere for bone display that FBX also exports.
        status = bpy.ops.import_scene.gltf(filepath=path, disable_bone_shape=True)
    if "FINISHED" not in status:
        raise ValueError(f"Failed to import {fmt}")
    if bpy.data.actions and fmt in ("glb", "fbx"):
        sc.frame_start = math.floor(min(a.frame_range[0] for a in bpy.data.actions))
        sc.frame_end = math.ceil(max(a.frame_range[1] for a in bpy.data.actions))


def main(dest):
    job = json.loads((dest / "exchange-job.json").read_text())
    scratch = Path(job["scratch"])
    fps = job.get("fps", 24)
    sc = scene(fps)
    if "frames" in job:
        with np.load(scratch / "frames.npz") as data:
            frames = data["positions"]
            sequence(sc, frames, data["faces"])
    else:
        load(sc, "glb", job["source"])
    data = {"source": facts(sc, "glb")}
    if job["export"]:
        for fmt, path in job["paths"].items():
            export(sc, fmt, Path(path), job)
    for fmt, path in job["paths"].items():
        sc = scene(fps)
        load(sc, fmt, path)
        info = data[fmt] = facts(sc, fmt)
        if "frames" in job:
            errors = []
            for i, expected in enumerate(frames):
                points = yup(evaluated(sc, i)[0])
                if points.shape != expected.shape:
                    raise ValueError(f"{fmt} cache vertex count changed at frame {i}")
                errors.append(float(np.linalg.norm(points-expected, axis=1).max()))
            info.update(frames_checked=len(errors), max_error_m=max(errors), worst_frame=int(np.argmax(errors)))
    (scratch / "measurements.json").write_text(json.dumps(data, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[sys.argv.index("--")+1]))

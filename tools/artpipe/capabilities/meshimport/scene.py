"""Read one model file and write a self-contained GLB."""
import json
from pathlib import Path
import sys

import bpy
from mathutils import Matrix, Vector


def load(path, up=None):
    ext = Path(path).suffix.lower()
    if up and ext in (".obj", ".stl", ".ply"):
        axes = dict(up_axis=up.upper(), forward_axis={"y": "NEGATIVE_Z", "z": "Y"}[up])
    else:
        axes = {}
    if ext == ".obj":
        bpy.ops.wm.obj_import(filepath=path, **axes)
    elif ext == ".stl":
        bpy.ops.wm.stl_import(filepath=path, **axes)
    elif ext == ".ply":
        bpy.ops.wm.ply_import(filepath=path, **axes)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=path, use_image_search=True)
    elif ext in (".gltf", ".glb"):
        bpy.ops.import_scene.gltf(filepath=path)
    else:
        bpy.ops.wm.usd_import(filepath=path)


def bounds(objects):
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    points = [o.matrix_world @ Vector(c) for o in (x.evaluated_get(graph) for x in objects) for c in o.bound_box]
    return [Vector(f(p[i] for p in points) for i in range(3)) for f in (min, max)]


def main(dest):
    job = json.loads((dest / "request.json").read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    load(job["input"], job.get("up"))
    scene = bpy.context.scene
    meshes = [o for o in scene.objects if o.type == "MESH" and o.data.polygons]
    if not meshes:
        raise ValueError("No surface with faces in this file. Point clouds and curves are not read")
    for obj in list(scene.objects):
        if obj.type in ("LIGHT", "CAMERA"):
            bpy.data.objects.remove(obj)
    gone = []
    for image in bpy.data.images:
        if image.source == "FILE" and not image.packed_file and not image.has_data and not image.size[0]:
            gone.append(Path(image.filepath.replace("\\", "/")).name)
    (dest / "gone.json").write_text(json.dumps(sorted(gone)))
    low, high = bounds(meshes)
    size = high - low
    factor = job["scale"]
    if job.get("height"):
        if size.z <= 0:
            raise ValueError("A flat model has no height to scale to")
        factor = job["height"] / size.z
    move = Vector((-(low.x + high.x) / 2, -(low.y + high.y) / 2, -low.z)) if job["ground"] else Vector()
    change = Matrix.Scale(factor, 4) @ Matrix.Translation(move)
    # One parent carries the change, so rigs and clips below it stay valid.
    if change != Matrix.Identity(4):
        root = bpy.data.objects.new("Model", None)
        scene.collection.objects.link(root)
        for obj in [o for o in scene.objects if o.parent is None and o != root]:
            obj.parent = root
        root.matrix_world = change
    bpy.ops.export_scene.gltf(filepath=str(dest / "model.glb"), export_animations=True)


if __name__ == "__main__":
    main(Path(sys.argv[sys.argv.index("--") + 1]))

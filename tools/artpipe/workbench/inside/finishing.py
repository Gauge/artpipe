"""Light mesh, unwrap, bake and one textured GLB from two meshes of the same parts. For Blender in the closed area; see ../finish.py.

Reads /work/finish.json and /work/low.glb, /work/high.glb with the same node names. Sizes in the settings are in mm."""
import fnmatch
import json
import math
import time
from pathlib import Path
from unittest.mock import patch

import bmesh
import bpy
import io_scene_gltf2
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
import numpy as np

import surfaces
from job_paths import WORK

MAPS = (("normal", "Non-Color", (.5, .5, 1, 1)), ("color", "sRGB", (.2, .2, .2, 1)), ("orm", "Non-Color", (1, .6, 0, 1)))
HELD = "held_normal"
started = time.monotonic()


def say(what, value=""):
    print(f"[{time.monotonic() - started:.0f} s] {what} {json.dumps(value) if value != '' else ''}".rstrip(), flush=True)


def alone(body):
    bpy.ops.object.select_all(action="DESELECT")
    body.select_set(True)
    bpy.context.view_layer.objects.active = body


def load(path, suffix):
    """{part: object} with the place in the file worked into the points."""
    before, authored, out = set(bpy.data.objects), {}, {}

    class ImportNames:
        def gather_import_node_after_hook(self, vnode, _node, body, gltf):
            index = vnode.mesh_node_idx
            if body.type == "MESH" and index is not None:
                name = gltf.data.nodes[index].name
                authored[body] = name if name is not None else f"node{index}"

    with patch.object(io_scene_gltf2, "glTF2ImportUserExtension", ImportNames, create=True):
        bpy.ops.import_scene.gltf(filepath=path)
    for body in [b for b in bpy.data.objects if b not in before and b.type == "MESH"]:
        if body not in authored:
            raise ValueError(f"cannot identify the source node for {body.name} in {path}")
        name = authored[body]
        if name in out:
            raise ValueError(f"{path} has more than one part named {name!r}")
        out[name] = body
        body.name = name + suffix
        alone(body)
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return out


def hold_normals(body):
    """Write the corner normals of the file beside the mesh, where welding cannot change them."""
    if body.data.has_custom_normals:
        held = np.empty(len(body.data.loops) * 3, "f4")
        body.data.corner_normals.foreach_get("vector", held)
        body.data.attributes.new(HELD, "FLOAT_VECTOR", "CORNER").data.foreach_set("vector", held)


def lighten(body, sharp, preserve_geometry=False):
    """Weld the points and make one face of every flat area. Returns what a reader wants to know of the mesh."""
    mesh, kept = bmesh.new(), None
    if preserve_geometry and body.data.has_custom_normals:
        # Kept normals are stored against their neighbours, so joining points would turn them.
        kept = [n.vector.copy() for n in body.data.corner_normals]
    mesh.from_mesh(body.data)
    if preserve_geometry:
        # The importer duplicates coincident corners at UV and normal seams.
        # Rejoin those for unwrapping without dissolving manufactured walls.
        bmesh.ops.remove_doubles(mesh, verts=mesh.verts, dist=1e-7)
    else:
        bmesh.ops.remove_doubles(mesh, verts=mesh.verts, dist=2e-6)
        bmesh.ops.dissolve_limit(mesh, angle_limit=math.radians(.4), verts=mesh.verts, edges=mesh.edges, use_dissolve_boundaries=False, delimit=set())
        bmesh.ops.dissolve_degenerate(mesh, edges=mesh.edges, dist=2e-6)
        for face in mesh.faces:
            face.smooth = True
        for edge in mesh.edges:
            edge.smooth = len(edge.link_faces) == 2 and edge.calc_face_angle(0) < math.radians(sharp)
    info = {"faces": len(mesh.faces), "quads": sum(len(f.verts) == 4 for f in mesh.faces), "open_edges": sum(len(e.link_faces) != 2 for e in mesh.edges)}
    mesh.to_mesh(body.data)
    mesh.free()
    if kept and len(kept) == len(body.data.loops):
        body.data.normals_split_custom_set(kept)
    if not preserve_geometry and body.data.has_custom_normals:
        alone(body)
        bpy.ops.mesh.customdata_custom_splitnormals_clear()
    return info


class Eye:
    """How much of a place is open to the outside: 0 shut in, 1 free."""

    def __init__(self, bodies):
        points, faces = [], []
        for body in bodies:
            faces += [[len(points) + i for i in p.vertices] for p in body.data.polygons]
            points += [v.co.copy() for v in body.data.vertices]
        self.tree, self.random = BVHTree.FromPolygons(points, faces), np.random.default_rng(17)
        ways = self.random.normal(size=(20, 3))
        self.ways = [Vector(w / np.linalg.norm(w)) for w in ways]

    def open(self, faces):
        """Mean over several places of the faces: the middle of a large face may lie under another part."""
        rows = [(f.normal, f.verts[0].co, f.verts[i].co, f.verts[i + 1].co) for f in faces for i in range(1, len(f.verts) - 1)]
        size = np.array([(c - a).cross(b - a).length for _, a, b, c in rows]) + 1e-15
        shares = []
        for i in self.random.choice(len(rows), 24 if size.sum() > 2e-4 else 10, p=size / size.sum()):
            normal, a, b, c = rows[i]
            u, v = self.random.random(2)
            if u + v > 1:
                u, v = 1 - u, 1 - v
            at = a + (b - a) * u + (c - a) * v + normal * 2e-5
            free = [self.tree.ray_cast(at, way)[0] is None for way in self.ways if way.dot(normal) > .05]
            shares.append(sum(free) / max(len(free), 1))
        return float(np.mean(shares))


def islands(mesh, uv):
    """Faces that hang together in the unwrap."""
    done = set()
    for first in mesh.faces:
        if first.index in done:
            continue
        todo, found = [first], []
        done.add(first.index)
        while todo:
            face = todo.pop()
            found.append(face)
            for a in face.loops:
                b = a.link_loop_radial_next
                if b is a or b.face.index in done:
                    continue
                if (a[uv].uv - b.link_loop_next[uv].uv).length < 1e-6 and (a.link_loop_next[uv].uv - b[uv].uv).length < 1e-6:
                    done.add(b.face.index)
                    todo.append(b.face)
        yield found


def unwrap(body, eye, chart, density=1):
    """Unwrap by direction, every island at one density. What the outside hardly sees gets less of the texture."""
    alone(body)
    while body.data.uv_layers:
        body.data.uv_layers.remove(body.data.uv_layers[0])
    body.data.uv_layers.new(name="UVMap")
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(chart), island_margin=0, area_weight=.6)
    bpy.ops.object.mode_set(mode="OBJECT")
    mesh, count = bmesh.new(), 0
    mesh.from_mesh(body.data)
    mesh.faces.ensure_lookup_table()
    mesh.faces.index_update()
    uv = mesh.loops.layers.uv.active
    matrix = body.matrix_world.to_3x3() if eye is None else Matrix.Identity(3)
    for faces in islands(mesh, uv):
        flat = long = way = 0
        for face in faces:
            q = [loop[uv].uv for loop in face.loops]
            long += sum((q[i] - q[i - 1]).length for i in range(len(q)))
            way += sum((matrix @ (v.co - w.co)).length for v, w in zip(face.verts, [face.verts[-1], *face.verts]))
            flat += abs(sum(q[i].cross(q[(i + 1) % len(q)]) for i in range(len(q)))) / 2
        widest = 1.5 * way / max(long, 1e-15)           # a sliver without area in the unwrap would grow over the whole texture
        if eye is None:
            area = 0.
            for face in faces:
                points = [matrix @ v.co for v in face.verts]
                area += sum((points[i] - points[0]).cross(points[i + 1] - points[0]).length / 2
                            for i in range(1, len(points) - 1))
            grow = min(math.sqrt(area / max(flat, 1e-15)), widest)
        else:
            seen = eye.open(faces)
            grow = min(math.sqrt(sum(f.calc_area() for f in faces) / max(flat, 1e-15)), widest) * (1 if seen > .12 else .3 if seen > .02 else .12) * density
        loops = [loop for face in faces for loop in face.loops]
        middle = sum((loop[uv].uv for loop in loops), Vector((0, 0))) / len(loops)
        for loop in loops:
            loop[uv].uv = (loop[uv].uv - middle) * grow
        count += 1
    mesh.to_mesh(body.data)
    mesh.free()
    return count


def texture_area(mesh):
    """Area of the face charts in the UV tile, before bake padding."""
    mesh.calc_loop_triangles()
    uv = np.empty((len(mesh.loops), 2), "f4")
    mesh.uv_layers[0].data.foreach_get("uv", uv.ravel())
    loops = np.empty((len(mesh.loop_triangles), 3), "i4")
    mesh.loop_triangles.foreach_get("loops", loops.ravel())
    used = 0.
    for start in range(0, len(loops), 65536):
        a, b, c = uv[loops[start:start + 65536]].transpose(1, 0, 2).astype(np.float64)
        ab, ac = b - a, c - a
        used += np.abs(ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]).sum() / 2
    return float(used)


def pack(bodies, gap, size=2048, *, measure=True, shape="CONCAVE"):
    bpy.ops.object.select_all(action="DESELECT")
    for body in bodies:
        body.select_set(True)
    bpy.context.view_layer.objects.active = bodies[0]
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.pack_islands(rotate=True, rotate_method="CARDINAL", scale=True, margin_method="FRACTION",
                           margin=gap / size, shape_method=shape)
    bpy.ops.object.mode_set(mode="OBJECT")
    return round(sum(texture_area(body.data) for body in bodies), 6) if measure else None


def triangles(body):
    """Shading weighted by the size of the faces or held from the file, then triangles, so that every program shows the same."""
    alone(body)
    if HELD in body.data.attributes:
        body.modifiers.new("cut", "TRIANGULATE").keep_custom_normals = True
        bpy.ops.object.modifier_apply(modifier="cut")
        held = np.empty(len(body.data.loops) * 3, "f4")
        body.data.attributes[HELD].data.foreach_get("vector", held)
        body.data.attributes.remove(body.data.attributes[HELD])
        body.data.normals_split_custom_set(held.reshape(-1, 3).tolist())
        return len(body.data.polygons)
    weight, cut = body.modifiers.new("weight", "WEIGHTED_NORMAL"), body.modifiers.new("cut", "TRIANGULATE")
    weight.keep_sharp, cut.keep_custom_normals, cut.min_vertices = True, True, 5
    for name in ("weight", "cut"):
        bpy.ops.object.modifier_apply(modifier=name)
    return sum(len(p.vertices) - 2 for p in body.data.polygons)


def dress(high, job, *, world=False):
    """Apply the workbench recipe while keeping authored transforms when requested."""
    made = {}
    coords = None
    if world:
        coords = bpy.data.objects.new("Recipe coordinates", None)
        bpy.context.scene.collection.objects.link(coords)
    for name, body in high.items():
        made[name] = surfaces.material(name, find(job, name), job, body.data.materials[0] if body.data.materials else None)
        material = made[name]["material"]
        body.data.materials.clear()
        body.data.materials.append(material)
        if coords is not None:
            for node in material.node_tree.nodes:
                if node.type == "TEX_COORD":
                    node.object = coords
    return made


def bake(low, high, job, *, switches=None, folder=WORK, label=None, audit=None, appearance=None):
    """Project each part from its registered master, within one texture set."""
    scene, size = bpy.context.scene, job["size"]
    native = switches is not None
    if switches is None:
        switches = {n: [one] for n, one in dress(high, job).items()}
    look, look_switches, look_cage = appearance or (high, switches, job["cage"])
    look_images = {}
    if appearance:
        for name, body in look.items():
            look_images[name] = [(node, node.image) for mat in body.data.materials
                                 for node in mat.node_tree.nodes if node.type == "TEX_IMAGE" and node.image]
        # Cycles can load image datablocks from render-hidden parts during a
        # selected-to-active bake. Bind only the finish part being projected.
        for nodes in look_images.values():
            for node, _ in nodes:
                node.image = None
    has_glow = any(one.get("glow") for rows in look_switches.values() for one in rows)
    scene.render.engine, scene.cycles.device, scene.cycles.use_denoising = "CYCLES", "CPU", False
    scene.cycles.samples = job["samples"]
    final = bpy.data.materials.new(label or job.get("name", "object"))
    final.use_nodes = True
    target = final.node_tree.nodes.new("ShaderNodeTexImage")
    final.node_tree.nodes.active = target
    for body in low.values():
        body.data.materials.clear()
        body.data.materials.append(final)
        body.visible_shadow = body.visible_diffuse = body.visible_glossy = False
        body.hide_render = True
    images = {}
    maps = MAPS
    if native:
        maps = (*MAPS[:2], ("marked", "Non-Color", (0, .6, 0, 1)), ("ao", "Non-Color", (1, 0, 0, 1)))
        if has_glow:
            maps = (*maps, ("emissive", "sRGB", (0, 0, 0, 1)))
    margin = job["padding"] if "padding" in job else max(2, int(job["gap"] * size / 2048 * .45))
    for what, space, empty in maps:
        image = images[what] = bpy.data.images.new(what, size, size, alpha=False)
        image.colorspace_settings.name, image.generated_color, target.image = space, empty, image
        shape = what in ("normal", "ao") or not appearance
        source, active, cage_mm = (high, switches, job["cage"]) if shape else (look, look_switches, look_cage)
        if appearance:
            for body in high.values():
                body.hide_render = not shape
            for body in look.values():
                body.hide_render = True
        for rows in active.values():
            for one in rows:
                one["show"](what)
        for name, body in low.items():
            alone(body)
            detailed = source[name]
            detailed.select_set(True)
            detailed.hide_render = False
            if appearance and not shape:
                for node, picture in look_images[name]:
                    node.image = picture
            body.hide_render = False
            cage = (cage_mm[name] if isinstance(cage_mm, dict) else cage_mm) / 1000
            result = bpy.ops.object.bake(type="NORMAL" if what == "normal" else "EMIT", use_selected_to_active=True, cage_extrusion=cage,
                                         max_ray_distance=3 * cage, margin=margin, margin_type="EXTEND",
                                         use_clear=False, normal_space="TANGENT")
            body.hide_render = True
            if appearance and not shape:
                detailed.hide_render = True
                for node, _ in look_images[name]:
                    node.image = None
            if "FINISHED" not in result:
                raise ValueError(f"Baking {what} failed for {name}")
        say("baked", what)
    for nodes in look_images.values():
        for node, picture in nodes:
            node.image = picture
    if native:
        audit(images, margin)
        bpy.data.images.remove(images.pop("ao"))
        images["orm"] = images.pop("marked")
    for what, image in images.items():
        image.filepath_raw, image.file_format = str(Path(folder) / f"{what}.png"), "PNG"
        image.save()
    surfaces.textured(final, images)
    if job.get("separate_materials"):
        for name, body in low.items():
            material = final.copy()
            material.name = f"baked_{name}"
            body.data.materials[0] = material


def find(job, name):
    for pattern, row in job["parts"].items():
        if fnmatch.fnmatch(name, pattern):
            return row
    raise SystemExit(f"finish.json names no surface for the part {name}")


def place(low, plan):
    """Every piece exists once. The object is made of placed copies that share its mesh and its share of the texture."""
    unknown = {row[0] for row in plan["place"]} - set(low)
    if unknown:
        raise SystemExit(f"the plan places pieces that do not exist: {', '.join(sorted(unknown))}")
    for name, body in low.items():
        shift = Vector((plan["offset"][name] / 1000, 0, 0)) - body.location
        for v in body.data.vertices:
            v.co -= shift
    placed = {}
    for i, (name, x, y, z, turn, sx, sy, sz) in enumerate(plan["place"]):
        copy = low[name].copy()
        copy.name = f"{name}_{i:03}"
        placed[f"{name}_{i:03}"] = copy
        bpy.context.scene.collection.objects.link(copy)
        copy.matrix_world = Matrix.Translation((x / 1000, y / 1000, z / 1000)) @ Matrix.Rotation(math.radians(turn), 4, "Z") @ Matrix.Diagonal((sx, sy, sz, 1))
    for body in low.values():
        bpy.data.objects.remove(body)
    return placed


def export(parts, bake_maps):
    names = {body: name for name, body in parts.items()}
    exported = set()

    class ExportNames:
        def gather_node_hook(self, node, body, _settings):
            if body in names:
                node.name = names[body]
                exported.add(body)

    bpy.ops.object.select_all(action="SELECT")
    with patch.object(io_scene_gltf2, "glTF2ExportUserExtension", ExportNames, create=True):
        bpy.ops.export_scene.gltf(filepath=str(WORK / "model.glb"), export_format="GLB",
                                  export_tangents=bake_maps, export_yup=True, use_selection=True)
    if exported != names.keys():
        raise ValueError("the exporter did not preserve all source part names")


def main():
    settings = json.loads((WORK / "finish.json").read_text())
    job = {"size": 2048, "samples": 4, "cage": .5, "gap": 5, "sharp": 62, "chart": 58, "bake": True, **settings}
    bpy.ops.wm.read_factory_settings(use_empty=True)
    low, high = load(str(WORK / "low.glb"), "_low"), load(str(WORK / "high.glb"), "_high") if job["bake"] else {}
    if job["bake"] and set(low) != set(high):
        raise SystemExit(f"the two meshes do not have the same parts: {', '.join(sorted(set(low) ^ set(high)))}")
    for name, body in low.items():
        if find(job, name).get("preserve_normals", job.get("preserve_normals", False)):
            hold_normals(body)
    info = {name: lighten(body, job["sharp"], find(job, name).get("preserve_geometry", job.get("preserve_geometry", False)))
            for name, body in low.items()}
    eye = Eye(low.values())
    for name, body in low.items():
        info[name]["islands"] = unwrap(body, eye, job["chart"], find(job, name).get("density", 1))
    used = pack(list(low.values()), job["gap"])
    for name, body in low.items():
        info[name]["triangles"] = triangles(body)
    (WORK / "mesh.json").write_text(json.dumps(info, indent=1))
    if job["bake"]:
        bake(low, high, job)
    for body in high.values():
        bpy.data.objects.remove(body)
    for name, body in low.items():
        body.hide_render = False
        body.name = body.data.name = name
        at = job.get("pivot", {}).get(name)
        middle = Vector([v / 1000 for v in at]) if at else sum((Vector(c) for c in body.bound_box), Vector()) / 8
        for v in body.data.vertices:
            v.co -= middle
        body.location = middle
    if job.get("assembly"):
        low = place(low, job["assembly"])
    export(low, job["bake"])
    say("result", {"parts": len(info), "triangles": sum(i["triangles"] for i in info.values()), "open_edges": sum(i["open_edges"] for i in info.values()),
                   "texture_used": used})


if __name__ == "__main__":
    main()

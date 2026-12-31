"""Run in headless Blender. Bake a self-contained static prop from a high mesh."""
import json
import math
from pathlib import Path
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from mesh_quality import topology_summary
from projection import audit_fallback, projection_audit, replace_rejected


def select(active, *others):
    bpy.ops.object.select_all(action="DESELECT")
    for obj in (active, *others):
        obj.select_set(True)
    bpy.context.view_layer.objects.active = active


def normalize(mesh, height):
    # Blender uses Z up. Move the geometry itself so the exported node is identity.
    xyz = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    mesh.vertices.foreach_get("co", xyz.ravel())
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    if not np.isfinite(xyz).all() or hi[2] <= lo[2]:
        raise ValueError("Expected finite geometry with nonzero height")
    center = Vector((lo + hi) / 2)
    center.z = lo[2]
    mesh.transform(Matrix.Scale(height / float(hi[2] - lo[2]), 4) @ Matrix.Translation(-center))
    mesh.update()


def material(name):
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:
        mat.use_nodes = True
    return mat


def import_high(job):
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=True)
    if "FINISHED" not in bpy.ops.import_scene.gltf(filepath=job["input"]):
        raise ValueError("Blender could not import the GLB")
    shown = set(bpy.context.view_layer.objects)
    parts = [o for o in bpy.context.scene.objects if o.type == "MESH" and o.data.polygons and o in shown]
    if not parts:
        raise ValueError("The scene of the GLB shows no mesh faces. Add the model's node to the scene")
    select(*parts)
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True, isolate_users=True)
    for part in parts:
        if not part.data.materials:
            part.data.materials.append(material("Clay"))
        for slot in part.material_slots:
            if not slot.material:
                slot.material = material("Clay")
    if len(parts) > 1:
        bpy.ops.object.join()
    high = parts[0]
    if "low" not in job:
        normalize(high.data, job["height"])
    return high


def weld(mesh, height, recalc=False):
    """Join glTF split vertices while retaining existing face-corner layers."""
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=height * 1e-7)
    if recalc:
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def face_outward(high, height):
    """Turn faces that look inward, and give open sheets a back, so that the bake sees the source from every side.

    The source keeps its own points, UVs, colours and corner normals. A corner normal that is broken or
    points against its face is dropped, and Blender computes that one from the shape.
    """
    mesh = high.data
    sharp = mesh.has_custom_normals
    if sharp:
        kept = np.empty((len(mesh.loops), 3), dtype=np.float32)
        mesh.corner_normals.foreach_get("vector", kept.ravel())
        mesh.attributes.new("source_normal", "FLOAT_VECTOR", "CORNER").data.foreach_set("vector", kept.ravel())
        select(high)
        bpy.ops.mesh.customdata_custom_splitnormals_clear()
    before = np.empty((len(mesh.polygons), 3), dtype=np.float32)
    mesh.polygons.foreach_get("normal", before.ravel())
    bm = bmesh.new()
    bm.from_mesh(mesh)
    mark = bm.faces.layers.int.new("face_id")
    for i, face in enumerate(bm.faces):
        face[mark] = i
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=height * 1e-7)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    turned, sheets, seen = set(), set(), set()
    for start in bm.faces:
        if start in seen:
            continue
        seen.add(start)
        piece, rims, edges = [start], 0, 0
        for face in piece:   # grows while it is walked
            for edge in face.edges:
                edges += 1
                rims += edge.is_boundary
                for other in edge.link_faces:
                    if other not in seen:
                        seen.add(other)
                        piece.append(other)
        if rims:
            sheets.update(f[mark] for f in piece)
        turned.update(f[mark] for f in piece if f.normal.dot(Vector(before[f[mark]])) < 0)
    bm.free()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    faces = list(bm.faces)
    bmesh.ops.reverse_faces(bm, faces=[faces[i] for i in turned])
    if sheets:
        bm.normal_update()
        copy = bmesh.ops.duplicate(bm, geom=[faces[i] for i in sheets])["geom"]
        backs = [f for f in copy if isinstance(f, bmesh.types.BMFace)]
        for vert in {v for f in backs for v in f.verts}:
            vert.co -= vert.normal * height * 1e-4
        bmesh.ops.reverse_faces(bm, faces=backs)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    if sharp:
        layer = mesh.attributes["source_normal"]
        wanted = np.empty((len(mesh.loops), 3), dtype=np.float32)
        layer.data.foreach_get("vector", wanted.ravel())
        mesh.attributes.remove(layer)
        face = np.empty((len(mesh.polygons), 3), dtype=np.float32)
        mesh.polygons.foreach_get("normal", face.ravel())
        count = np.empty(len(mesh.polygons), dtype=np.int32)
        mesh.polygons.foreach_get("loop_total", count)
        side = (wanted * np.repeat(face, count, axis=0)).sum(1)
        wanted[side < 0] *= -1
        wanted[~np.isfinite(wanted).all(1) | ~(np.abs(side) > .05)] = 0   # zero asks for the computed normal
        mesh.normals_split_custom_set(wanted)


VOXEL_FACES = 6_000_000   # about 9 GB in Blender, and some minutes for each reduction


def grids(mesh, size, wall):
    """The voxel grids to try. A large surface, such as a crown of single leaves, gets no grid it cannot afford."""
    sides = 1 if wall else 2   # an open sheet comes out with a skin on both sides
    faces = sides * sum(p.area for p in mesh.polygons) / (size * size)
    return [grid for grid in ((384,) if wall else (384, 768, 1152)) if faces * grid * grid <= VOXEL_FACES] or [192]


def closed_copy(high, height, wall=0.):
    """The source as one closed body without colours: it gives the shape of the prop and the thickness of its walls.

    `wall` thickens open sheets inwards by that share of the size. A sheet without it becomes two skins so close
    together that a reduction tears them.
    """
    solid = bpy.data.objects.new("Solid", clean_copy(high))
    bpy.context.scene.collection.objects.link(solid)
    select(solid)
    mesh = solid.data
    weld(mesh, height, recalc=True)
    damaged = not closed(mesh)
    if damaged:
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary], sides=12)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.to_mesh(mesh)
        bm.free()
        mesh.update()
    if not closed(mesh):
        if wall:
            thicken = solid.modifiers.new("Wall", "SOLIDIFY")
            thicken.thickness, thicken.offset = wall * max(solid.dimensions), -1
            bpy.ops.object.modifier_apply(modifier=thicken.name)
            mesh = solid.data
        opened, best = mesh, None
        # A wall thinner than a voxel comes out full of holes, and the background shows through them as specks.
        for grid in grids(opened, max(solid.dimensions), wall):
            solid.data = mesh = opened.copy()
            mesh.remesh_voxel_size = max(solid.dimensions) / grid
            if "FINISHED" not in bpy.ops.object.voxel_remesh() or not closed(solid.data):
                break
            mesh = solid.data
            bodies = drop_crumbs(mesh, max(solid.dimensions) * .015)
            holes = bodies - (len(mesh.vertices) - len(mesh.edges) + len(mesh.polygons)) // 2
            if best and holes >= best[0]:
                break
            best = holes, mesh, grid
            if not holes:
                break
        if not best:
            raise ValueError("PROJECTION_SOURCE: could not close the mesh. Run `meshfix` on it first")
        holes, mesh, grid = best
        solid.data = mesh
        print(f"meshprep: closed on a grid of {grid}, {holes} holes through the body, {len(mesh.polygons)} faces")
        # Flat areas of the voxel surface give the reduction nothing to choose by, and it would leave slivers.
        points = np.empty((len(mesh.vertices), 3), dtype=np.float32)
        mesh.vertices.foreach_get("co", points.ravel())
        points += np.random.default_rng(7).normal(0, max(solid.dimensions) * 2e-5, points.shape)
        mesh.vertices.foreach_set("co", points.ravel())
        mesh.update()
    return solid, damaged


def drop_crumbs(mesh, size):
    """Remove loose bodies smaller than `size`, unless that is all there is. Returns how many bodies stay."""
    bm = bmesh.new()
    bm.from_mesh(mesh)
    seen, crumbs, bodies, small = set(), [], 0, 0
    for start in bm.verts:
        if start in seen:
            continue
        seen.add(start)
        body = [start]
        for vert in body:   # grows while it is walked
            for edge in vert.link_edges:
                other = edge.other_vert(vert)
                if other not in seen:
                    seen.add(other)
                    body.append(other)
        bodies += 1
        if max(max(v.co[i] for v in body) - min(v.co[i] for v in body) for i in range(3)) < size:
            crumbs += body
            small += 1
    if crumbs and len(crumbs) < len(bm.verts):
        bmesh.ops.delete(bm, geom=crumbs, context="VERTS")
        bm.to_mesh(mesh)
        mesh.update()
        bodies -= small
    bm.free()
    return bodies


def clean_copy(high):
    mesh = bpy.data.meshes.new("Prop")
    mesh.from_pydata([v.co[:] for v in high.data.vertices], [],
                     [p.vertices[:] for p in high.data.polygons])
    return mesh


def closed(mesh):
    bm = bmesh.new()
    bm.from_mesh(mesh)
    ok = bool(bm.faces) and all(e.is_manifold and e.is_contiguous for e in bm.edges)
    bm.free()
    return ok


def flaws(mesh):
    """Count what the check of the finished file rejects, by the same rules."""
    pos = np.array([v.co[:] for v in mesh.vertices], dtype=np.float32).reshape(-1, 3)
    tri = np.array([p.vertices[:] for p in mesh.polygons], dtype=np.int32).reshape(-1, 3)
    topo = topology_summary(pos, tri)
    return sum(topo[k] for k in ("open_edges", "nonmanifold_edges", "degenerate_triangles", "duplicate_triangles",
                                 "winding_conflicts"))


def mend(mesh):
    """Take out what a triangle limit leaves behind: slivers, folded pairs of faces and the small holes after them."""
    bm = bmesh.new()
    bm.from_mesh(mesh)
    for turn in range(8):
        bmesh.ops.dissolve_degenerate(bm, dist=3e-6, edges=list(bm.edges))
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=3e-6)
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
        # First the smallest face at a crowded edge. What is still tangled after that is cut out whole.
        tangled = [e for e in bm.edges if len(e.link_faces) > 2]
        crowded = ({f for e in tangled for f in e.link_faces} if turn > 1 else
                   {min(e.link_faces, key=lambda f: f.calc_area()) for e in tangled})
        if turn > 1:
            crowded |= {f for e in bm.edges if e.is_boundary for v in e.verts if not v.is_manifold for f in v.link_faces}
        # Two faces on the same three points are a shell that shrank to nothing.
        folded = {f for e in bm.edges if len(e.link_faces) == 2
                  and set(e.link_faces[0].verts) == set(e.link_faces[1].verts) for f in e.link_faces}
        thin = {f for f in bm.faces if f.calc_area() < 1e-11}
        bmesh.ops.delete(bm, geom=list(crowded | folded | thin), context="FACES")
        bmesh.ops.delete(bm, geom=[e for e in bm.edges if not e.link_faces], context="EDGES")
        rim = [e for e in bm.edges if e.is_boundary]
        if not rim:
            break
        bmesh.ops.holes_fill(bm, edges=rim, sides=0)
    bmesh.ops.triangulate(bm, faces=list(bm.faces))
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def surface_error(a, b):
    """Root mean square distance between two surfaces, both ways, so a lost part counts."""
    graph = bpy.context.evaluated_depsgraph_get()
    gaps = []
    for one, other in ((a, b), (b, a)):
        tree = BVHTree.FromObject(other, graph)
        points = [p.center for p in one.data.polygons]
        gaps += [tree.find_nearest(p)[3] for p in points[::max(1, len(points) // 8192)]]
    return math.sqrt(sum(g * g for g in gaps if g is not None) / max(1, len(gaps)))


VOXELS = {"voxel": 1., "voxel coarser": 1.15, "voxel coarsest": 1.4}   # one size may leave a flaw that the next has not


def reduce_mesh(low, job, solid, repaired, fallback=True):
    """Try each way to reach the triangle limit and keep the one closest to the source."""
    budget = job["max_triangles"]
    original = low.data
    best = None
    # QuadriFlow only takes geometry that was closed from the start.
    methods = (["keep"] if len(original.loop_triangles) <= budget else
               ["decimate", *VOXELS] if repaired else ["quadriflow", "decimate", *VOXELS])
    for method in methods:
        if method in VOXELS and (best or not fallback):   # blocky, only for a body the others cannot reduce
            break
        low.modifiers.clear()
        low.data = original.copy()
        mesh = low.data
        try:
            if method == "quadriflow":
                result = bpy.ops.object.quadriflow_remesh(
                    use_mesh_symmetry=False, target_faces=budget // 2, seed=job["seed"] % 2**31)
                if "FINISHED" not in result or not all(len(p.vertices) == 4 for p in mesh.polygons):
                    raise ValueError("QuadriFlow did not return a quad mesh")
            elif method in VOXELS:
                area = sum(p.area for p in mesh.polygons)
                mesh.remesh_voxel_size = max(max(low.dimensions) / 256, VOXELS[method] * math.sqrt(area / (2 * budget)))
                if "FINISHED" not in bpy.ops.object.voxel_remesh():
                    raise ValueError("Voxel remesh failed")

            # Remesh face targets are approximate. Triangulate before capping
            # and baking so the engine uses exactly the same tangent basis.
            tri = low.modifiers.new("Triangles", "TRIANGULATE")
            bpy.ops.object.modifier_apply(modifier=tri.name)
            for limit in (budget, budget * .99, budget * .96):
                if len(mesh.polygons) > budget:
                    dec = low.modifiers.new("Triangle limit", "DECIMATE")
                    dec.ratio = limit / len(mesh.polygons)
                    dec.use_collapse_triangulate = True
                    bpy.ops.object.modifier_apply(modifier=dec.name)
                if len(mesh.polygons) > 2 * budget:
                    raise ValueError(f"The surface is too tangled, {len(mesh.polygons)} triangles are left")
                if flaws(mesh):
                    mend(mesh)
                if len(mesh.polygons) <= budget and not flaws(mesh):
                    break
            else:
                raise ValueError(f"Result has {len(mesh.polygons)} triangles and {flaws(mesh)} flaws")
            bpy.ops.object.shade_smooth_by_angle(angle=math.radians(60))
            bpy.context.view_layer.update()
            error = surface_error(solid, low)
            print(f"meshprep: {method}, {len(mesh.loop_triangles)} triangles, off by {error:.6f}")
            if best is None or error < best[0]:
                best = error, low.data, method
        except (AttributeError, RuntimeError, ValueError) as exc:
            print(f"meshprep: {method} failed: {exc}")
    if not best:
        raise ValueError("Could not produce a closed mesh within budget. Inspect source or raise max_triangles")
    low.modifiers.clear()
    low.data = best[1]
    return {"reduced_by": best[2], "shape_error": best[0]}


def unwrap(low, margin):
    low.data.uv_layers.new(name="UVMap")
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    if "FINISHED" not in bpy.ops.uv.smart_project(island_margin=margin, margin_method="FRACTION"):
        raise ValueError("Smart UV project failed")
    bpy.ops.object.mode_set(mode="OBJECT")


def glows(mat):
    """Whether the source shows light of its own on this material."""
    shader = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if not shader:
        return False
    color, strength = shader.inputs["Emission Color"], shader.inputs["Emission Strength"]
    return ((strength.is_linked or strength.default_value > 0)
            and (color.is_linked or max(color.default_value[:3]) > 0))


def emission_pass(mat, packing, glow=False):
    # Project unlit base color even for fully metallic surfaces. Reuse the
    # importer's factors, texture nodes and vertex colors without resampling UVs.
    tree = mat.node_tree
    shader = next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if not shader:
        unlit = next((n for n in tree.nodes if n.type == "EMISSION"), None)
        if not unlit:
            raise ValueError(f"Unsupported source material: {mat.name}")
    emit = tree.nodes.new("ShaderNodeEmission")
    surface = tree.get_output_node("ALL").inputs["Surface"]
    tree.links.new(emit.outputs[0], surface)

    def transfer(src, dst):
        if src.is_linked:
            tree.links.new(src.links[0].from_socket, dst)
        else:
            dst.default_value = src.default_value

    if glow:
        if glows(mat):
            transfer(shader.inputs["Emission Color"], emit.inputs["Color"])
            transfer(shader.inputs["Emission Strength"], emit.inputs["Strength"])
        else:
            emit.inputs["Color"].default_value = (0, 0, 0, 1)
    elif packing:
        rgb = tree.nodes.new("ShaderNodeCombineColor")
        rgb.inputs[0].default_value = 1.  # hit mask, replaced with low-mesh AO
        if shader:
            transfer(shader.inputs["Roughness"], rgb.inputs[1])
            transfer(shader.inputs["Metallic"], rgb.inputs[2])
        else:
            rgb.inputs[1].default_value = 1
        tree.links.new(rgb.outputs[0], emit.inputs["Color"])
    else:
        transfer(shader.inputs["Base Color"] if shader else unlit.inputs["Color"], emit.inputs["Color"])


def surface_gap(high, low):
    """How far the reduced surface strays from the source, either way."""
    graph = bpy.context.evaluated_depsgraph_get()
    gaps = []
    for a, b in ((low, high), (high, low)):
        tree = BVHTree.FromObject(b, graph)
        points = [v.co for v in a.data.vertices] + [p.center for p in a.data.polygons]
        gaps += [tree.find_nearest(p)[3] for p in points[::max(1, len(points) // 4096)]]
    return float(np.percentile([g for g in gaps if g is not None], 99))


def projection_limits(high, low=None):
    """Measure the first inside-to-outside crossing along sampled inward normals."""
    tree = BVHTree.FromObject(high, bpy.context.evaluated_depsgraph_get())
    extent = max(high.dimensions)
    eps = extent * 1e-6
    distances = []
    faces = high.data.polygons
    for i in range(0, len(faces), max(1, len(faces) // 4096)):
        face = faces[i]
        normal = face.normal
        _, hit, _, depth = tree.ray_cast(face.center - normal*eps, -normal)
        if hit is not None and hit.dot(normal) < 0 and depth > eps:
            distances.append(depth + eps)
    if not distances:
        raise ValueError("PROJECTION_SOURCE: no measurable wall thickness")
    measured = thickness = float(np.percentile(distances, 10))
    # A raw reconstruction has two shells almost touching. Their gap is not a wall, and a cage
    # that thin misses the surface and leaves black patches.
    if thickness < extent * 1e-3:
        thickness = extent * .006
    # Leave room for error on *both* sides of the target, without reaching
    # a second wall. Reject any local exceptions with the tangent-space test.
    cage = min(extent * .025, thickness * .22)
    if low:
        # A small triangle budget cuts corners by more than that, and the bake would miss them.
        cage = max(cage, min(surface_gap(high, low) * 1.25, thickness * .24))
    limits = {"wall_p10": thickness, "wall_samples": len(distances),
              "cage_extrusion": cage, "max_ray_distance": cage * 2}
    return limits if thickness == measured else {**limits, "wall_measured": measured}


def bake(high, low, job, dest, parts=None, cage=None, solid=None):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = job["samples"]
    scene.cycles.seed = job["seed"] % 2**31
    scene.render.threads_mode = "FIXED"
    scene.render.threads = job["threads"]
    size = job["texture_size"]
    padding = max(2, size // 128)
    if parts:
        slots = [s.name if s else "Unassigned" for s in low.data.materials] or ["Unassigned"]
        ids = [p.material_index + 1 for p in low.data.polygons]
        low.data.materials.clear()
        uv = np.array([l.uv[:] for l in low.data.uv_layers.active.data])
        if not np.isfinite(uv).all() or uv.min() < -1e-5 or uv.max() > 1.00001:
            raise ValueError("All target UVs must fit the selected tile")
    else:
        unwrap(low, padding / size)
    select(low, high)
    mat = material("Baked PBR")
    mat.use_backface_culling = True
    low.data.materials.append(mat)
    tree = mat.node_tree
    limits = projection_limits(solid or high, None if parts else low)
    if cage:
        # A custom cage starts the projection farther from the target surface.
        offset = max((v.co - c.co).length for v, c in zip(low.data.vertices, cage.data.vertices))
        limits["max_ray_distance"] += offset
        limits["cage_extrusion"] = 0.
        limits["max_cage_offset"] = offset

    def project(name, kind, *, selected=True):
        node = tree.nodes.new("ShaderNodeTexImage")
        image = bpy.data.images.new(name, width=size, height=size, alpha=False, is_data=name not in ("BaseColor", "Emissive"))
        node.image = image
        tree.nodes.active = node
        result = bpy.ops.object.bake(type=kind, use_selected_to_active=selected, use_clear=True,
                                     use_cage=bool(cage and selected),
                                     cage_object=cage.name if cage and selected else "",
                                     cage_extrusion=limits["cage_extrusion"] if not cage else 0.,
                                     max_ray_distance=limits["max_ray_distance"],
                                     margin=padding, margin_type="EXTEND", normal_space="TANGENT")
        if "FINISHED" not in result:
            raise ValueError(f"Cycles could not bake {name}")
        return node

    normal = project("Normal", "NORMAL")
    select(low)
    high.hide_render = True
    # Local AO on the final clean prop. Limit the horizon so deep recesses
    # don't bake distant walls or the whole interior of a vessel into black.
    ambient = tree.nodes.new("ShaderNodeAmbientOcclusion")
    ambient.only_local = True
    ambient.samples = 8
    limits["ao_distance"] = min(max(low.dimensions) * .2, limits["wall_p10"] * 3)
    ambient.inputs["Distance"].default_value = limits["ao_distance"]
    emit = tree.nodes.new("ShaderNodeEmission")
    surface = tree.get_output_node("ALL").inputs["Surface"]
    shader = surface.links[0].from_socket
    tree.links.new(ambient.outputs["AO"], emit.inputs["Color"])
    tree.links.new(emit.outputs[0], surface)
    ao = project("Occlusion", "EMIT", selected=False)
    tree.links.new(shader, surface)
    tree.nodes.remove(ambient)
    tree.nodes.remove(emit)
    high.hide_render = False
    select(low, high)
    for source in set(high.data.materials):
        emission_pass(source, packing=False)
    base = project("BaseColor", "EMIT")
    for source in set(high.data.materials):
        emission_pass(source, packing=True)
    orm = project("ORM", "EMIT")
    glow = None
    if any(glows(source) for source in set(high.data.materials)):
        for source in set(high.data.materials):
            emission_pass(source, packing=False, glow=True)
        glow = project("Emissive", "EMIT")

    def pixels(node):
        values = np.empty((size, size, 4), dtype=np.float32)
        node.image.pixels.foreach_get(values.ravel())
        return values

    packed = pixels(orm)
    tangent_pixels = pixels(normal)
    occlusion = pixels(ao)[:, :, 0]
    missed = packed[:, :, 0] < .5
    mesh = low.data
    positions = np.array([v.co[:] for v in mesh.vertices])
    triangles = positions[[p.vertices[:] for p in mesh.polygons]]
    uv = np.array([l.uv[:] for l in mesh.uv_layers.active.data]).reshape(-1, 3, 2)
    coverage = np.zeros_like(missed)
    audit = projection_audit(triangles, uv, np.rint(tangent_pixels[:, :, 2] * 255),
                             np.rint(occlusion * 255), missed, coverage, limits=job)

    if parts:
        from surface_bake import analyse
        limits.update(analyse(low, parts, ids, uv, triangles, missed, job.get("bake_maps", []), dest),
                      materials={str(i+1): m for i, m in enumerate(slots)},
                      supplied_cage=bool(cage), uv_set=job.get("uv_set", 0),
                      uv_tile=job.get("uv_tile", [0, 0]), pivot=job.get("pivot", [0, 0, 0]))

    # Reject reverse-facing projections in every channel. Grow adjacent good
    # samples into small misses only. The quality gate uses the *raw* rates too.
    rejected = missed | (tangent_pixels[:, :, 2] < .5)
    base_pixels = pixels(base)
    if "decal" in job:
        decal = bpy.data.images.load(job["decal"])
        if tuple(decal.size) != (size, size):
            raise ValueError("decal must match texture_size")
        rgba = np.empty_like(base_pixels)
        decal.pixels.foreach_get(rgba.ravel())
        alpha = rgba[..., 3:]
        base_pixels[..., :3] = rgba[..., :3] * alpha + base_pixels[..., :3] * (1-alpha)
    # Never keep an opposite-wall sample, even on isolated subpixel islands
    # with no valid neighbour. The audit retains the original rejected area.
    invalid = rejected & coverage
    packed[invalid] = (0., 1., 0., 1.)
    tangent_pixels[invalid] = (.5, .5, 1., 1.)
    good = coverage & ~rejected
    base_pixels[invalid] = np.median(base_pixels[good], axis=0) if good.any() else (.5, .5, .5, 1.)
    light = []
    if glow:
        light = [np.clip(pixels(glow), 0, 1)]
        light[0][invalid] = (0., 0., 0., 1.)
    unfilled = replace_rejected(coverage, rejected, (packed, base_pixels, tangent_pixels, *light), padding)
    audit_fallback(audit, triangles, uv, unfilled, max_fraction=job.get("max_fallback_fraction"))
    packed[:, :, 0] = occlusion
    for node, values in ((orm, packed), (base, base_pixels), (normal, tangent_pixels), *([(glow, light[0])] if glow else ())):
        node.image.pixels.foreach_set(values.ravel())
        node.image.update()
    tree.nodes.remove(ao)

    bsdf = tree.nodes["Principled BSDF"].inputs
    tree.links.new(base.outputs["Color"], bsdf["Base Color"])
    if glow:
        tree.links.new(glow.outputs["Color"], bsdf["Emission Color"])
        bsdf["Emission Strength"].default_value = 1
    tangent = tree.nodes.new("ShaderNodeNormalMap")
    tree.links.new(normal.outputs["Color"], tangent.inputs["Color"])
    tree.links.new(tangent.outputs["Normal"], bsdf["Normal"])
    split = tree.nodes.new("ShaderNodeSeparateColor")
    tree.links.new(orm.outputs["Color"], split.inputs[0])
    tree.links.new(split.outputs[1], bsdf["Roughness"])
    tree.links.new(split.outputs[2], bsdf["Metallic"])
    # Blender's glTF exporter recognizes the additional Occlusion input here.
    group = bpy.data.node_groups.get("glTF Material Output")
    if not group:
        group = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
        group.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    output = tree.nodes.new("ShaderNodeGroup")
    output.node_tree = group
    tree.links.new(split.outputs[0], output.inputs["Occlusion"])
    return {**limits, "raw": audit}


def rear_view(high, low, dest):
    """Rear orthographic review from the same CPU session and baked material."""
    high.hide_render = True
    scene = bpy.context.scene
    bpy.context.view_layer.update()
    radius = low.dimensions.length
    center = sum((Vector(p) for p in low.bound_box), Vector()) / 8
    eye = Vector((0, 1, .2)).normalized()
    bpy.ops.object.camera_add(location=center + eye * (2 * radius))
    cam = bpy.context.object
    cam.rotation_euler = (-eye).to_track_quat("-Z", "Y").to_euler()
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = radius * 1.05
    cam.data.clip_start = radius * .01
    cam.data.clip_end = radius * 10
    scene.camera = cam
    scene.world.use_nodes = False
    scene.world.color = (.5, .5, .5)
    arm = Vector((1., 2., 2.))
    bpy.ops.object.light_add(type="AREA", location=center + arm * radius)
    light = bpy.context.object
    light.rotation_euler = (-arm).to_track_quat("-Z", "Y").to_euler()
    light.data.energy = 120 * radius**2
    light.data.size = 1.5 * radius
    scene.render.resolution_percentage = 100
    scene.render.resolution_x = scene.render.resolution_y = 256
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(dest / "rear.png")
    bpy.ops.render.render(write_still=True)


def main(dest):
    job = json.loads((dest / "meshprep.json").read_text())
    high = import_high(job)
    parts = cage = solid = None
    shape = {}
    if "low" in job:
        from surface_bake import target
        repaired = False
        low, parts = target(job, "low", select)
        if "cage" in job:
            cage, _ = target(job, "cage", select)
            if ([p.vertices[:] for p in low.data.polygons] != [p.vertices[:] for p in cage.data.polygons]
                    or len(cage.data.vertices) != len(low.data.vertices)):
                raise ValueError("Cage must match target vertex order and topology")
            cage.hide_render = True
    else:
        plain = bpy.data.objects.new("Source", high.data.copy())
        bpy.context.scene.collection.objects.link(plain)
        face_outward(high, job["height"])
        for wall in (0., .015, None):
            solid, repaired = closed_copy(plain, job["height"], wall or 0.)
            low = bpy.data.objects.new("Prop", solid.data.copy())
            bpy.context.scene.collection.objects.link(low)
            select(low)
            try:
                shape = reduce_mesh(low, job, solid, repaired, fallback=wall is None)
                break
            except ValueError:
                if wall is None:
                    raise
                bpy.data.objects.remove(low)
                bpy.data.objects.remove(solid)
                print(f"meshprep: a wall of {wall} does not hold")
        bpy.data.objects.remove(plain)
        shape["wall_added"] = wall or 0.
        solid.hide_render = True
    result = {**bake(high, low, job, dest, parts, cage, solid=solid), **shape}
    (dest / "projection.json").write_text(json.dumps({**result, "repaired": repaired}, indent=2))
    # Keep high and low registered during baking. Only the final asset needs
    # the exact height and bottom-centre pivot after reduction.
    if parts:
        x, y, z = job.get("pivot", [0, 0, 0])
        low.data.transform(Matrix.Translation((-x, z, -y)))
    else:
        normalize(low.data, job["height"])
    select(low)
    result = bpy.ops.export_scene.gltf(filepath=str(dest / "prop.glb"), export_format="GLB",
                                       use_selection=True, export_animations=False, export_tangents=True)
    if "FINISHED" not in result:
        raise ValueError("GLB export failed")
    rear_view(high, low, dest)


if __name__ == "__main__":
    for directory in sys.argv[sys.argv.index("--") + 1:]:
        main(Path(directory))

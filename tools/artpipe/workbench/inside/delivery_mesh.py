"""Reduce and bake registered, named parts for the workbench delivery command."""
from collections import defaultdict
from fnmatch import fnmatchcase
import json
import math
import os
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np

import bake_inputs
import finishing as finish
from mesh_reduce import collapsed, fused, pieces
from projection import audit_fallback, projection_audit, replace_rejected, surface_areas, uv_overlap
from job_paths import WORK, job_path


def import_parts(job, path, names, suffix=""):
    old = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(job_path(path)))
    bodies = {obj.name: obj for obj in bpy.context.view_layer.objects if obj not in old and obj.type == "MESH"}
    aliases = job["aliases"][path]
    missing = [name for name in names if aliases[name] not in bodies]
    if missing or len(bodies) != len(names):
        raise ValueError(f"Blender did not import the expected parts in {Path(path).name}. Missing: {missing}")
    by_name = {name: bodies[aliases[name]] for name in names}
    imported = set(bpy.data.objects) - old
    if suffix:
        counter = 0
        for obj in sorted(imported, key=lambda one: one.name):
            label = f"{suffix}{counter:06}"
            while label in bpy.data.objects:
                counter += 1
                label = f"{suffix}{counter:06}"
            obj.name = label
            counter += 1
    for obj in by_name.values():
        if obj.data.users > 1:
            obj.data = obj.data.copy()
    return by_name, imported


def origins(bodies, pivots):
    # Record descendant frames before changing a parent origin. Carry the mesh
    # in local coordinates so all points stay where the master put them.
    scene = bpy.context.view_layer
    scene.update()
    objects = {child for body in bodies.values() for child in [body, *body.children_recursive]}
    world = {obj: obj.matrix_world.copy() for obj in objects}

    def depth(obj):
        return 1 + depth(obj.parent) if obj.parent else 0

    for name, point in pivots.items():
        obj = bodies[name]
        matrix = world[obj].copy()
        matrix.translation = Vector(point) / 1000
        obj.data.transform(matrix.inverted() @ world[obj])
        world[obj] = matrix
    for obj in sorted(objects, key=depth):
        obj.matrix_world = world[obj]
        scene.update()


def prepare(body, sharp):
    """Weld glTF corner splits and keep each geometric shell as a separate budget item."""
    mesh = body.data.copy()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    epsilon = max(body.bound_box[6][i] - body.bound_box[0][i] for i in range(3)) * 1e-7
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=epsilon)
    bmesh.ops.dissolve_degenerate(bm, edges=list(bm.edges), dist=epsilon)
    for edge in bm.edges:
        if len(edge.link_faces) != 2 or edge.calc_face_angle(0) >= sharp:
            edge.smooth = False
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    result = pieces(mesh)
    bpy.data.meshes.remove(mesh)
    if not result:
        raise ValueError(f"{body.name} has no nondegenerate triangles")
    return result


def count(mesh):
    return sum(len(face.vertices) - 2 for face in mesh.polygons)


def features(mesh, sharp):
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.index_update()
    weights = dict.fromkeys(range(len(mesh.vertices)), 1.)
    closed = all(len(edge.link_faces) == 2 for edge in bm.edges)
    for edge in bm.edges:
        faces = edge.link_faces
        if len(faces) != 2 or faces[0].material_index != faces[1].material_index or edge.calc_face_angle(0) >= sharp:
            for vert in edge.verts:
                weights[vert.index] = .08
    bm.free()
    return weights, closed


def caps(rows, budget):
    """Distribute the remaining triangles by area with a floor and a source-count cap."""
    floor = np.array([row["min"] for row in rows])
    top = np.array([row["count"] for row in rows])
    if sum(floor) > budget:
        raise ValueError(f"Triangle budget {budget} is below the {sum(floor)} triangles reserved for locked parts and shell minima")
    if sum(top) <= budget:
        return top
    weight = np.array([row["weight"] for row in rows])
    spare = budget - sum(floor)
    lo, hi = 0, max((top - floor) / weight)
    for _ in range(42):
        mid = (lo + hi) / 2
        if np.minimum(top - floor, weight * mid).sum() <= spare:
            lo = mid
        else:
            hi = mid
    shares = np.minimum(top - floor, weight * lo)
    whole = shares.astype(int)
    change = budget - int(sum(floor + whole))
    order = np.argsort(-(shares - whole), kind="stable")
    whole[order[whole[order] < (top - floor)[order]][:change]] += 1
    return floor + whole


def simplify(row, limit):
    mesh, original = row["mesh"], row["count"]
    if original <= limit:
        return mesh.copy()
    # A collapse takes two faces off a closed shell. Try the budget first,
    # then compensate for modifier rounding without dropping whole shells.
    ratio = min(1, (limit + .49) / original)
    for _ in range(5):
        got = collapsed(mesh, ratio, row["weights"])
        size = count(got)
        if 0 < size <= limit:
            return got
        bpy.data.meshes.remove(got)
        if size == 0:
            break
        ratio *= .95 * limit / size
    raise ValueError(f"Could not keep a shell of {row['part']} within {limit} triangles. Raise the budget or lock the part")


def triangles(body, *, uv=False):
    mesh = body.data
    mesh.calc_loop_triangles()
    positions = np.empty((len(mesh.vertices), 3), "f4")
    mesh.vertices.foreach_get("co", positions.ravel())
    world = np.array(body.matrix_world)
    points = positions @ world[:3, :3].T + world[:3, 3]
    ids = np.asarray([tri.vertices[:] for tri in mesh.loop_triangles])
    if not uv:
        return points, ids
    coords = np.empty((len(mesh.loops), 2), "f4")
    mesh.uv_layers.active.data.foreach_get("uv", coords.ravel())
    return points[ids], coords[[tri.loops[:] for tri in mesh.loop_triangles]]


def export(path, objects, *, tangents=True):
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        if obj.name in bpy.context.view_layer.objects:
            obj.select_set(True)
    if "FINISHED" not in bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB", use_selection=True,
                                                    export_tangents=tangents, export_animations=False):
        raise ValueError(f"Could not export {path.name}")


def reduce(job):
    bodies, objects = import_parts(job, job["model"], job["names"])
    if job["pivot"]:
        origins(bodies, job["pivot"])
    originals, rows = {n: body.data for n, body in bodies.items()}, []
    sharp = math.radians(job["sharp"])
    for name, body in bodies.items():
        keep = any(fnmatchcase(name, pattern) for pattern in job["keep"])
        if keep:
            rows.append(dict(part=name, count=count(body.data), min=count(body.data), weight=1, mesh=body.data))
            continue
        for mesh in prepare(body, sharp):
            size = count(mesh)
            if not size:
                bpy.data.meshes.remove(mesh)
                continue
            weights, closed = features(mesh, sharp)
            area = sum(face.area for face in mesh.polygons)
            scale = abs(body.matrix_world.to_3x3().determinant()) ** (2 / 3)
            rows.append(dict(part=name, mesh=mesh, count=size, min=min(size, 12 if closed else 2),
                             weights=weights, weight=max(1e-18, area * scale) ** .7 * size ** .15))
    for index, budget in enumerate(job["budgets"]):
        simplified = defaultdict(list)
        for row, limit in zip(rows, caps(rows, budget)):
            simplified[row["part"]].append(simplify(row, limit))
        for name, body in bodies.items():
            body.data = fused(simplified[name])
        export(WORK / f"lod{index}.glb", objects, tangents=any(b.data.uv_layers for b in bodies.values()))
        for name, body in bodies.items():
            body.data = originals[name]
            for mesh in simplified[name]:
                bpy.data.meshes.remove(mesh)
        print(f"Reduced triangle budget {budget}", flush=True)


def set_stats(bodies):
    areas = []
    for body in bodies:
        points, uv = triangles(body, uv=True)
        a, b = (uv[:, 1:] - uv[:, :1]).transpose(1, 0, 2)
        areas.append((float(surface_areas(points).sum()), float(abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / 2)))
    return np.array(areas)


def texture_groups(low, packing):
    if packing == "atlas":
        return {"atlas": low}
    return {f"part{index:03}": {n: body} for index, (n, body) in enumerate(low.items(), 1)}


def texture_bounds(bodies):
    values = []
    for body in bodies:
        layer = body.data.uv_layers.active.data
        coords = np.empty(len(layer) * 2, "f4")
        layer.foreach_get("uv", coords)
        values.append(coords)
    return min(float(x.min()) for x in values), max(float(x.max()) for x in values)


def fits_tile(bounds):
    return -1e-5 <= bounds[0] <= bounds[1] <= 1.00001


def weld_chart_target(body):
    """Join glTF corner splits for charting while retaining their authored normals."""
    data = body.data
    normals = [n.vector[:] for n in data.corner_normals]
    mesh = bmesh.new()
    mesh.from_mesh(data)
    mesh.faces.ensure_lookup_table()
    label = "delivery_corner"
    while label in data.attributes:
        label += "_"
    source = mesh.loops.layers.int.new(label)
    for face in mesh.faces:
        for loop, original in zip(face.loops, data.polygons[face.index].loop_indices):
            loop[source] = original
    original_faces = len(mesh.faces)
    extent = max(body.bound_box[6][i] - body.bound_box[0][i] for i in range(3))
    bmesh.ops.remove_doubles(mesh, verts=list(mesh.verts), dist=extent * 1e-7)
    if len(mesh.faces) == original_faces and len(mesh.verts) < len(data.vertices):
        mesh.to_mesh(data)
        mapping = data.attributes[label]
        data.normals_split_custom_set([normals[value.value] for value in mapping.data])
        data.attributes.remove(mapping)
        data.update()
    mesh.free()


def shrink_charts(body, ratio):
    """Shrink inside the packed UV rectangles so the gutters keep their width."""
    mesh = bmesh.new()
    mesh.from_mesh(body.data)
    mesh.faces.index_update()
    uv = mesh.loops.layers.uv.active
    for island in finish.islands(mesh, uv):
        loops = [loop[uv] for face in island for loop in face.loops]
        middle = Vector([(min(loop.uv[i] for loop in loops) + max(loop.uv[i] for loop in loops)) / 2
                         for i in range(2)])
        for loop in loops:
            loop.uv = middle + (loop.uv - middle) * ratio
    mesh.to_mesh(body.data)
    mesh.free()


def check_layout(group, size):
    bodies = list(group.values())
    if not fits_tile(texture_bounds(bodies)):
        raise ValueError("The target UVs must fit in one texture tile")
    uv = np.concatenate([triangles(body, uv=True)[1] for body in bodies])
    evidence = uv_overlap(uv, min(size, 512))
    if evidence["status"] == "fail":
        raise ValueError(f"The target UVs overlap at {evidence['overlap_texels']} interior samples")
    return evidence


def layout(low, groups, job):
    """Pixel density comes from world area. Each texture set uses the same density."""
    largest, gap = job["size"], job["padding"] * 2 + 2
    for body in low.values():
        weld_chart_target(body)
    islands = {n: finish.unwrap(body, None, job["chart"]) for n, body in low.items()}
    shape = "AABB" if job["packing"] == "part" or sum(islands.values()) > 1000 else "CONCAVE"
    natural = {}
    for key, group in groups.items():
        bodies = list(group.values())
        finish.pack(bodies, gap, largest, measure=False, shape=shape)
        bounds = texture_bounds(bodies)
        if not fits_tile(bounds):
            count = sum(islands[n] for n in group)
            raise ValueError(f"{key}: {count} UV islands did not fit {largest}px with {job['padding']}px padding. Increase texture size or chart angle, or reduce padding")
        area, uv = set_stats(bodies).sum(axis=0)
        if area <= 0 or uv <= 0:
            raise ValueError(f"{key} has no usable UV area")
        natural[key] = largest * math.sqrt(uv / area)
    common = min(natural.values())
    smallest = 2 ** math.ceil(math.log2(max(32, 8 * job["padding"])))
    for key, group in groups.items():
        bodies = list(group.values())
        count = sum(islands[n] for n in group)
        # Each chart needs its own gutter. Leave usable area between gutters
        # before retrying a tighter per-part layout.
        room = 3 * math.sqrt(count)
        guess = largest * common / natural[key]
        size = min(largest, max(smallest, 2 ** math.ceil(math.log2(max(guess, gap * room)))))
        density = natural[key]
        repacked = False
        while size < largest:
            finish.pack(bodies, gap, size, measure=False, shape=shape)
            repacked = True
            area, uv = set_stats(bodies).sum(axis=0)
            density = size * math.sqrt(uv / area)
            if density >= common * .999 and fits_tile(texture_bounds(bodies)):
                break
            size = min(largest, size * 2)
        if repacked and size == largest:
            finish.pack(bodies, gap, size, measure=False, shape=shape)
            area, uv = set_stats(bodies).sum(axis=0)
            density = size * math.sqrt(uv / area)
        if shape == "AABB" and density > common * 1.001:
            for body in bodies:
                shrink_charts(body, common / density)
        areas = set_stats(bodies)
        densities = size * np.sqrt(areas[:, 1] / areas[:, 0])
        area, uv = areas.sum(axis=0)
        density = size * math.sqrt(uv / area)
        low_uv, high_uv = texture_bounds(bodies)
        print(f"Packed {key}: {size}px, {count} islands, UV {low_uv:.8g} to {high_uv:.8g}", flush=True)
        yield key, group, dict(set=key, size=size, texels_per_m=density, packing_shape=shape, uv_overlap=check_layout(group, size),
                               parts=[dict(name=n, islands=islands[n], texels_per_m=float(texels))
                                      for n, texels in zip(group, densities)])


def packed_layout(groups, job):
    records = job["uv_plan"]
    if set(groups) != {row["set"] for row in records}:
        raise ValueError("Texture grouping differs from the supplied UV plan")
    for row in records:
        key = row["set"]
        group = groups[key]
        if list(group) != [p["name"] for p in row["parts"]]:
            raise ValueError("Part order differs from the supplied UV plan")
        if any(not b.data.uv_layers.active for b in group.values()):
            raise ValueError("A packed target needs active UVs on every part")
        row = {**row, "uv_overlap": check_layout(group, row["size"])}
        yield key, group, row


def pack_target(job):
    low, objects = import_parts(job, job["model"], job["names"])
    groups = texture_groups(low, job["packing"])
    records = []
    triangulate(low)
    for key, group, record in layout(low, groups, job):
        placeholder = bpy.data.materials.new(key)
        for body in group.values():
            body.data.materials.clear()
            body.data.materials.append(placeholder)
        records.append(record)
    export(WORK / "model.glb", objects, tangents=True)
    (WORK / "uv.json").write_text(json.dumps(dict(packing=job["packing"], padding=job["padding"], sets=records), indent=2))


def projection_image(images, group, margin, stats, limits):
    def pixels(image):
        out = np.empty((image.size[1], image.size[0], 4), dtype=np.float32)
        image.pixels.foreach_get(out.ravel())
        return out

    packed, normal, color, ao = (pixels(images[key]) for key in ("marked", "normal", "color", "ao"))
    extra = [pixels(images["emissive"])] if "emissive" in images else []
    geometry = {n: triangles(body, uv=True) for n, body in group.items()}
    points, uv = (np.concatenate(rows) for rows in zip(*geometry.values()))
    shape_miss, look_miss = ao[:, :, 1] < .5, packed[:, :, 0] < .5
    missed = shape_miss | look_miss
    blue = np.rint(normal[:, :, 2] * 255)
    coverage = np.zeros_like(missed)
    occlusion = np.rint(ao[:, :, 0] * 255)
    audit = projection_audit(points, uv, blue, occlusion, missed, coverage, limits=limits)
    audit["hit_fraction"] = 1. - audit["miss_fraction"]
    normal_invalid = shape_miss | (blue < 128)
    wrong_shape, wrong_look = normal_invalid & coverage, look_miss & coverage
    good = coverage & ~look_miss
    packed[wrong_look] = (1, .65, 0, 1)
    normal[wrong_shape] = (.5, .5, 1, 1)
    ao[wrong_shape] = (1, 1, 0, 1)
    color[wrong_look] = np.median(color[good], axis=0) if good.any() else (.5, .5, .5, 1.)
    for plane in extra:
        plane[wrong_look] = (0, 0, 0, 1)
    unfilled = (replace_rejected(coverage, look_miss, (packed, color, *extra), margin)
                | replace_rejected(coverage, normal_invalid, (normal, ao), margin))
    audit_fallback(audit, points, uv, unfilled, max_fraction=limits["max_fallback_fraction"])
    parts = []
    part_coverage = np.zeros_like(coverage)
    for name, (positions, charts) in geometry.items():
        part_coverage.fill(False)
        row = projection_audit(positions, charts, blue, occlusion, missed, part_coverage, limits=limits)
        audit_fallback(row, positions, charts, unfilled & part_coverage, max_fraction=limits["max_part_fallback_fraction"])
        row["covered_texels"] = int(part_coverage.sum())
        row["hit_fraction"] = 1. - row["miss_fraction"]
        if row["hit_fraction"] <= 1e-12:
            row["codes"].append("PROJECTION_NO_HITS")
            row["status"], row["ok"] = "not checked", False
        else:
            row["status"] = "pass" if row["ok"] else "fail"
        parts.append({"name": name, **row})
    audit["ok"] &= all(row["ok"] for row in parts)
    audit["status"] = ("pass" if audit["ok"] else "not checked"
                       if all(row["status"] == "not checked" for row in parts) else "fail")
    audit["parts"] = parts
    audit["limits"] = {key: limits[key] for key in ("max_miss_fraction", "max_fallback_fraction", "max_part_fallback_fraction")}
    audit.update(shape_miss_texels=int((shape_miss & coverage).sum()),
                 appearance_miss_texels=int(wrong_look.sum()), covered_texels=int(coverage.sum()))
    # Extend the repaired values into the reserved UV gutters. Otherwise
    # a repaired island edge can still sample the old failed bake on a mip.
    outside = coverage.copy()
    for _ in range(margin):
        prior = outside.copy()
        outside[1:] |= prior[:-1]
        outside[:-1] |= prior[1:]
        outside[:, 1:] |= prior[:, :-1]
        outside[:, :-1] |= prior[:, 1:]
    replace_rejected(outside, ~coverage, (packed, normal, color, ao, *extra), margin)
    stats.update(audit)
    packed[:, :, 0] = ao[:, :, 0]
    for name, array in zip(("marked", "normal", "color", "emissive"), (packed, normal, color, *extra)):
        images[name].pixels.foreach_set(array.ravel())
        images[name].update()


def cage_mm(low, high):
    """A bounded per-part estimate. Thin walls can still need an authored cage distance."""
    a, fa = triangles(low)
    b, fb = triangles(high)
    tree = BVHTree.FromPolygons(b.tolist(), fb.tolist(), all_triangles=True)
    probes = np.concatenate((a, a[fa].mean(axis=1)))
    distances = [hit[3] for p in probes[::max(1, len(probes) // 4096)]
                 if (hit := tree.find_nearest(Vector(p)))[0] is not None]
    extent = max(float(np.ptp(a, axis=0).max()), 1e-9)
    return 1000 * max(extent * .0002, min(extent * .015, float(np.quantile(distances, .99)) * 1.4))


def triangulate(low):
    for body in low.values():
        # Triangulate before Cycles and glTF export use the shading basis.
        finish.alone(body)
        cut = body.modifiers.new("Bake triangles", "TRIANGULATE")
        cut.min_vertices, cut.keep_custom_normals = 4, True
        bpy.ops.object.modifier_apply(modifier=cut.name)


def bake_one(job, high, model, names, folder, preparations, appearance):
    low, objects = import_parts(job, model, names)
    groups = texture_groups(low, job["packing"])
    c = job.get("cage")
    cages = {n: c if c is not None else cage_mm(low[n], high[n]) for n in low}
    projection = None
    if appearance:
        look, look_switches = appearance
        look_cage = job.get("appearance_cage")
        projection = look, look_switches, {
            n: look_cage if look_cage is not None else cage_mm(low[n], look[n]) for n in low}
    triangulate(low)
    for body in low.values():
        body.hide_render = True
        body.visible_shadow = body.visible_diffuse = body.visible_glossy = False
    report = []
    sets = packed_layout(groups, job) if job.get("uv_plan") is not None else layout(low, groups, job)
    for key, group, record in sets:
        atlas = folder / key
        atlas.mkdir(parents=True, exist_ok=True)
        stats = {}
        def audit(images, margin):
            projection_image(images, group, margin, stats, job)
        finish.bake(group, high, {**job, "size": record["size"], "cage": cages}, switches=preparations,
                    folder=atlas, label=key, audit=audit, appearance=projection)
        for part in record["parts"]:
            name = part["name"]
            part.update(cage_mm=cages[name], appearance_cage_mm=projection[2][name] if projection else cages[name])
        report.append({**record, "projection": stats})
    (folder / "bake.json").write_text(json.dumps(report, indent=2))
    failed = [row["set"] for row in report if not row["projection"]["ok"]]
    if failed:
        raise ValueError(f"Projection did not qualify for {', '.join(failed)}. See the per-part checks in {folder / 'bake.json'}")
    for name, body in low.items():
        body.hide_render = False
        body.visible_shadow = body.visible_diffuse = body.visible_glossy = True
    export(folder / "model.glb", objects)
    for obj in objects:
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.orphans_purge(do_recursive=True)


def imported_materials(bodies):
    preparations = {}
    replaced = set()
    for name, body in bodies.items():
        if not body.data.materials:
            material = bpy.data.materials.new(name)
            material.use_nodes = True
            body.data.materials.append(material)
        copies = {}
        for i, mat in enumerate(body.data.materials):
            replaced.add(mat)
            if mat not in copies:
                copied = mat.copy()
                reach = max(body.dimensions) * .05
                copies[mat] = bake_inputs.original(copied, reach)
            body.data.materials[i] = copies[mat]["material"]
        preparations[name] = list(copies.values())
    for material in replaced:
        if material.users == 0:
            bpy.data.materials.remove(material)
    return preparations


def bake(job):
    high, _ = import_parts(job, job["high"], job["names"], "_delivery_master")
    if job.get("recipe"):
        preparations = {n: [one] for n, one in finish.dress(high, job["recipe"], world=True).items()}
    else:
        preparations = imported_materials(high)
    appearance = None
    if job.get("appearance"):
        look, _ = import_parts(job, job["appearance"], job["names"], "_delivery_appearance")
        appearance = look, imported_materials(look)
    for i, (model, names) in enumerate(zip(job["models"], job["model_names"], strict=True)):
        folder = WORK if len(job["models"]) == 1 else WORK / f"lod{i}"
        bake_one(job, high, model, names, folder, preparations, appearance)


def main():
    job = json.loads((WORK / "request.json").read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if job["action"] == "reduce":
        reduce(job)
    elif job["action"] == "pack":
        pack_target(job)
    else:
        scene = bpy.context.scene
        scene.render.threads_mode = "FIXED"
        scene.render.threads = int(os.environ.get("THREADS", 1))
        bake(job)


if __name__ == "__main__":
    main()

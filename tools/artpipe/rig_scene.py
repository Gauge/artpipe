"""Bind a static GLB in Blender. All landmarks use Blender world coordinates (+Z up)."""
import json
import math
from pathlib import Path
import sys

import bmesh
import bpy
from mathutils import Vector
import numpy as np


def humanoid(lo, hi):
    """Simple T-pose template with horizontal arms and separated, straight legs."""
    x, y = ((lo + hi) / 2)[:2]
    height, width = hi.z - lo.z, hi.x - lo.x
    if min(height, width) <= 0:
        raise ValueError("Humanoid template needs nonzero height and width")

    def point(offset, z, depth=0):
        return (x + width * offset, y + depth * height, lo.z + z * height)

    bones = []

    def chain(parent, names, pts):
        for name, start, end in zip(names, pts, pts[1:]):
            bones.append(dict(name=name, head=start, tail=end, parent=parent))
            parent = len(bones) - 1

    chain(None, ["hips", "spine", "chest", "head"], [point(0, z) for z in (.49, .56, .68, .83, .98)])
    for side, sign in ((".l", 1), (".r", -1)):
        chain(2, ["upperarm" + side, "lowerarm" + side, "hand" + side],
              [point(sign * w, .78) for w in (.1, .27, .42, .49)])
        chain(0, ["upperleg" + side, "lowerleg" + side, "foot" + side],
              [point(sign * .055, z, d) for z, d in ((.49, 0), (.27, -.01), (.055, 0), (.03, -.08))])
    return bones


def off_body(bones, meshes, far=.03):
    """Bones whose middle lies outside the figure by more than `far` of its height."""
    from mathutils.bvhtree import BVHTree

    points, faces = [], []
    for obj in meshes:
        first = len(points)
        points += [obj.matrix_world @ v.co for v in obj.data.vertices]
        faces += [tuple(first + i for i in p.vertices) for p in obj.data.polygons]
    tree = BVHTree.FromPolygons(points, faces)
    heights = [p.z for p in points]
    limit, out = far * (max(heights) - min(heights)), []
    for bone in bones:
        middle = (Vector(bone["head"]) + Vector(bone["tail"])) / 2
        at, normal, _, distance = tree.find_nearest(middle)
        if at and distance > limit and (middle - at).dot(normal) > 0:
            out.append(bone["name"])
    return out


def armature(bones, size):
    bpy.ops.object.select_all(action="DESELECT")
    data = bpy.data.armatures.new("Skeleton")
    rig = bpy.data.objects.new("Rig", data)
    bpy.context.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    created = []
    for i, spec in enumerate(bones):
        bone = data.edit_bones.new(spec["name"])
        parent = spec["parent"]
        if parent is not None:
            if not 0 <= parent < i:
                raise ValueError(f"Invalid parent for {bone.name}")
            bone.parent = created[parent]
        bone.head, bone.tail = spec["head"], spec["tail"]
        # UniRig may quantize the tip of a leaf onto its origin.
        if bone.length < size * 1e-6:
            bone.tail = bone.head + Vector((0, 0, size * .01))
        created.append(bone)
    bpy.ops.object.mode_set(mode="OBJECT")
    return rig


def reachable(obj):
    """Tell whether the straight way from a surface point to a bone stays inside the mesh. The side of a head is
    as near to the shoulder as to the neck, but the way to the shoulder leaves the head."""
    from mathutils.bvhtree import BVHTree

    obj.data.calc_loop_triangles()
    points = [v.co.copy() for v in obj.data.vertices]
    faces = [tuple(t.vertices) for t in obj.data.loop_triangles]
    if not faces:
        return None
    tree = BVHTree.FromPolygons(points, faces, all_triangles=True)
    skip = 2e-3 * max(max(axis) - min(axis) for axis in zip(*points))

    def test(point, target):
        way = Vector(target) - Vector(point)
        length = way.length
        if length <= 2 * skip:
            return True
        way /= length
        return tree.ray_cast(Vector(point) + way * skip, way, length - skip)[0] is None

    return test


def distance_weights(points, bones, limit, reach=None):
    """Nearest segments with inverse squared distance falloff, bounded working memory. A bone that reach()
    refuses gets no weight, unless it refuses all the near ones."""
    start = np.array([tuple(b.head_local) for b in bones])
    edge = np.array([tuple(b.tail_local) for b in bones]) - start
    length2 = np.sum(edge * edge, axis=1)
    for offset in range(0, len(points), 512):
        delta = points[offset:offset + 512, None, :] - start
        t = np.clip(np.sum(delta * edge, axis=2) / length2, 0, 1)
        d2 = np.sum((delta - t[:, :, None] * edge) ** 2, axis=2)
        for i, row in enumerate(d2):
            ids = row.argsort()[:limit]
            if reach:
                point = points[offset + i]
                ids = [k for k in ids if reach(point, start[k] + t[i, k] * edge[k])] or ids
            weights = 1 / np.maximum(row[ids], 1e-16)
            yield zip(ids, weights / weights.sum())


def smooth_weights(obj, rows, count, limit, rounds=24):
    """Even out weights along the surface so that neighbours bend together. Copies on a UV seam stay equal.
    Close neighbours count most, or the ends of a very short edge would drift apart and tear the surface."""
    weights = np.zeros((len(rows), count), np.float32)
    for i, row in enumerate(rows):
        for bone, weight in row:
            weights[i, bone] = weight
    edges = np.array([e.vertices[:] for e in obj.data.edges], dtype=int).reshape(-1, 2)
    points = np.array([v.co[:] for v in obj.data.vertices])
    size = max(float(np.ptp(points, axis=0).max()), 1e-9)
    _, first, weld = np.unique(np.rint(points / size * 1e6).astype(np.int64), axis=0,
                               return_index=True, return_inverse=True)
    weld = weld.reshape(-1)
    if not len(edges):
        return rows
    a, b = weld[edges].T
    length = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    pull = (1 / np.maximum(length, .02 * max(np.median(length), 1e-9)))[:, None]
    values = weights[first].astype(float)
    near = np.maximum(np.bincount(np.r_[a, b], np.r_[pull, pull][:, 0], len(first)), 1e-9)[:, None]
    for _ in range(rounds):
        total = values * near
        np.add.at(total, a, values[b] * pull)
        np.add.at(total, b, values[a] * pull)
        values = total / (2 * near)
    if count > limit:
        # Lower every weight by the largest one that must go, so that dropping it makes no step.
        values = np.maximum(values - np.sort(values, axis=1)[:, -limit - 1, None], 0)
        flat = values.sum(axis=1) <= 0
        values[flat] = weights[first][flat]
    values /= values.sum(axis=1, keepdims=True)
    return [[(k, values[i, k]) for k in np.flatnonzero(values[i])] for i in weld]


def select(active, *others):
    bpy.ops.object.select_all(action="DESELECT")
    for obj in (active, *others):
        obj.select_set(True)
    bpy.context.view_layer.objects.active = active


def heat(obj, rig):
    select(rig, obj)
    if "FINISHED" not in bpy.ops.object.parent_set(type="ARMATURE_AUTO"):
        raise RuntimeError("Blender cancelled automatic binding")


def voxel_proxy(proxy, meshes, resolution):
    # The imported objects have already been flattened into the same frame.
    # Build a separate surface without the source's vertex groups or UV seams.
    points, faces = [], []
    for obj in meshes:
        offset = len(points)
        points.extend(v.co[:] for v in obj.data.vertices)
        faces.extend(tuple(i + offset for i in p.vertices) for p in obj.data.polygons)
    span = float(np.ptp(np.asarray(points), axis=0).max())
    if not span or not faces:
        raise RuntimeError("No surface to remesh")
    mesh = proxy.data
    mesh.from_pydata(points, [], faces)
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=span * 1e-6)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    select(proxy)
    mesh.remesh_voxel_size = span / resolution
    if "FINISHED" not in bpy.ops.object.voxel_remesh():
        raise RuntimeError("Blender cancelled voxel remeshing")
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        if (not bm.faces or not all(v.is_manifold for v in bm.verts)
                or not all(e.is_manifold and e.is_contiguous for e in bm.edges)):
            raise RuntimeError("Voxel proxy is empty or not watertight")
    finally:
        bm.free()


def read_weights(obj, limit):
    names = [group.name for group in obj.vertex_groups]
    return [sorted(((g.weight, names[g.group]) for g in vertex.groups
                    if g.weight > 0 and math.isfinite(g.weight)), reverse=True)[:limit]
            for vertex in obj.data.vertices]


def transfer(proxy, obj, weights, limit):
    # Read back by name. Group indices need not agree between the two meshes.
    obj.vertex_groups.clear()
    select(proxy, obj)
    result = bpy.ops.object.data_transfer(data_type="VGROUP_WEIGHTS", use_create=True,
                                          vert_mapping="POLYINTERP_NEAREST",
                                          layers_select_src="ALL", layers_select_dst="NAME")
    if "FINISHED" not in result:
        raise RuntimeError(f"Data Transfer cancelled for {obj.name}")
    for i, row in enumerate(read_weights(obj, limit)):
        if not weights[i]:
            weights[i] = row


def islands(mesh):
    """Connect triangle corners including duplicated copies on UV seams."""
    from retarget_skin import seam_groups

    parent = list(range(len(mesh.vertices)))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    mesh.calc_loop_triangles()
    points = np.array([v.co[:] for v in mesh.vertices])
    faces = np.array([t.vertices[:] for t in mesh.loop_triangles])
    for face in faces:
        parent[root(face[1])] = root(face[0])
        parent[root(face[2])] = root(face[0])
    if len(faces):
        for group in seam_groups(points, faces):
            for i in group[1:]:
                parent[root(i)] = root(group[0])
    groups = {}
    for i in range(len(parent)):
        groups.setdefault(root(i), []).append(i)
    for indices in groups.values():
        bounds = points[indices]
        yield indices, (bounds.min(axis=0) + bounds.max(axis=0)) / 2


def arms_of(bones):
    """The arm bones with their collarbones, both shoulder joints, and the neck and skull joints of a biped. None without them."""
    import re
    from biped import canonical, infer_bones

    try:
        named = infer_bones(bones) if all(re.fullmatch(r"bone_\d+", b.name) for b in bones) else {
            b.name: canonical(b.name) for b in bones}
    except StopIteration:
        return None
    by_role = {role: next(b for b in bones if b.name == name) for name, role in named.items()}
    if not {"upperarml", "upperarmr", "head"} <= by_role.keys():
        return None
    ways = {role: [*reversed(by_role[role].parent_recursive), by_role[role]] for role in ("upperarml", "upperarmr", "head")}
    left, right, up = (ways[role] for role in ("upperarml", "upperarmr", "head"))
    fork = next((b for b in reversed(left) if b in right), None)
    if fork is None or fork not in up or by_role["head"] == fork:
        return None
    arms = {b for way in (left, right) for b in [way[way.index(fork) + 1], *way[way.index(fork) + 1].children_recursive]}
    neck = up[up.index(fork) + 1:][:2]
    if arms & set(up):
        return None
    return {b.name for b in arms}, [left[-1].head_local, right[-1].head_local], neck[0], neck[-1]


def free_of_arms(meshes, bones):
    """Hair, hats, glasses and brows that are pieces of their own follow no arm. Heat and distance give every loose piece
    a share of the shoulders it can see, and it swings out when the arms go down. Pieces that reach down to the shoulders
    (long hair, a hood, armour) or close around the neck (a collar, a scarf) keep their weights."""
    parts = arms_of(bones)
    if not parts:
        return None
    arms, shoulders, neck, skull = parts
    floor = max(p.z for p in shoulders)
    middle, half = (shoulders[0].x + shoulders[1].x) / 2, abs(shoulders[0].x - shoulders[1].x) * 3 / 8
    top, low = np.array(skull.head_local), np.array(neck.parent.head_local)
    if top[2] <= floor or not half:
        return None
    report = {"pieces": 0, "vertices": 0}
    for obj in meshes:
        points = np.array([v.co[:] for v in obj.data.vertices])
        if points[:, 2].max() <= top[2]:
            continue
        inside = {group.index for group in obj.vertex_groups if group.name in arms}
        for indices, centre in islands(obj.data):
            at = points[indices]
            if at[:, 2].min() <= floor or at[:, 2].max() <= top[2] or abs(centre[0] - middle) > half:
                continue
            ring = at[at[:, 2] < top[2]]
            axis = low + (top - low) * ((ring[:, 2] - low[2]) / (top[2] - low[2]))[:, None]
            around = np.arctan2(*(ring - axis)[:, 1::-1].T)
            if len(set(((around + math.pi) / (2 * math.pi) * 8).astype(int) % 8)) >= 7:
                continue
            changed = 0
            for i in indices:
                row = [(g.group, g.weight) for g in obj.data.vertices[i].groups if g.weight > 0]
                rest = [(k, w) for k, w in row if k not in inside]
                if len(rest) == len(row):
                    continue
                for k, _ in row:
                    if k in inside:
                        obj.vertex_groups[k].remove([i])
                total = sum(w for _, w in rest)
                for k, w in rest:
                    obj.vertex_groups[k].add([i], w / total, "REPLACE")
                if not rest:
                    obj.vertex_groups[skull.name].add([i], 1., "REPLACE")
                changed += 1
            report["pieces"] += bool(changed)
            report["vertices"] += changed
    return report


def bind(meshes, rig, job):
    mode, limit = job["skinning"], job["max_influences"]
    counts = dict(heat=0, proxy=0, distance=0, rigid=0)
    fixed = job.get("rigid_parts", {})
    missing = fixed.keys() - {obj.name for obj in meshes}
    unknown = set(fixed.values()) - set(rig.data.bones.keys())
    if missing or unknown:
        raise ValueError(f"Unknown rigid_parts meshes {sorted(missing)} or bones {sorted(unknown)}")
    rows, partial = {}, {}
    issues = []
    for obj in meshes:
        obj.vertex_groups.clear()
        if obj.name in fixed:
            continue
        if mode == "heat":
            try:
                heat(obj, rig)
            except RuntimeError as exc:
                issues.append(str(exc))
        rows[obj] = read_weights(obj, limit)
        if mode == "heat" and any(rows[obj]) and not all(rows[obj]):
            # Heat runs on each piece between texture seams alone. Where it leaves points out, for example behind the
            # inner wall of hollow trousers, pieces next to them follow other bones. Take the whole mesh from the proxy.
            partial[obj], rows[obj] = rows[obj], [[] for _ in rows[obj]]
        counts["heat"] += sum(map(bool, rows[obj]))

    repair = [obj for obj in rows if not all(rows[obj])]
    proxy_info = None
    if repair and mode in ("heat", "proxy"):
        surface = bpy.data.meshes.new("Binding proxy")
        proxy = bpy.data.objects.new("Binding proxy", surface)
        bpy.context.collection.objects.link(proxy)
        proxy_info = {"resolution": job["proxy_resolution"], "watertight": False}
        try:
            voxel_proxy(proxy, rows, job["proxy_resolution"])
            proxy_info.update(watertight=True, vertices=len(surface.vertices), faces=len(surface.polygons))
            heat(proxy, rig)
            for obj in repair:
                try:
                    transfer(proxy, obj, rows[obj], limit)
                except RuntimeError as exc:
                    issues.append(str(exc))
        except RuntimeError as exc:
            issues.append(str(exc))
        finally:
            bpy.data.objects.remove(proxy, do_unlink=True)
            bpy.data.meshes.remove(surface)
        counts["proxy"] = sum(sum(map(bool, weights)) for weights in rows.values()) - counts["heat"]
        for obj, weights in partial.items():
            if not any(rows[obj]):              # no proxy: what heat found is still better than distance alone
                rows[obj] = weights
                counts["heat"] += sum(map(bool, weights))

    bones = list(rig.data.bones)
    for obj in meshes:
        obj.parent = rig
        if not any(m.type == "ARMATURE" and m.object == rig for m in obj.modifiers):
            obj.modifiers.new("Skin", "ARMATURE").object = rig
        obj.vertex_groups.clear()
        groups = {bone.name: obj.vertex_groups.new(name=bone.name) for bone in bones}
        if obj.name in fixed:
            count = len(obj.data.vertices)
            groups[fixed[obj.name]].add(list(range(count)), 1., "REPLACE")
            counts["rigid"] += count
            continue
        weights = rows[obj]
        if mode == "island":
            parts = list(islands(obj.data))
            centres = np.array([centre for _, centre in parts])
            for (indices, _), row in zip(parts, distance_weights(centres, bones, 1)):
                group, _ = next(row)
                groups[bones[int(group)].name].add(indices, 1., "REPLACE")
                counts["rigid"] += len(indices)
            continue
        missing = []
        for i, row in enumerate(weights):
            if not row:
                missing.append(i)
                continue
            total = sum(w for w, _ in row)
            for w, name in row:
                groups[name].add([i], w / total, "REPLACE")
        if missing:
            counts["rigid" if mode == "rigid" else "distance"] += len(missing)
            points = np.array([tuple(obj.data.vertices[i].co) for i in missing])
            near = list(map(list, distance_weights(points, bones, 1 if mode == "rigid" else limit, reachable(obj))))
            if mode != "rigid" and len(missing) == len(weights):
                near = smooth_weights(obj, near, len(bones), limit)
            for i, row in zip(missing, near):
                for group, weight in row:
                    groups[bones[int(group)].name].add([i], float(weight), "REPLACE")

    freed = free_of_arms([obj for obj in rows], bones) if mode in ("heat", "proxy", "distance") else None
    vertices = sum(len(obj.data.vertices) for obj in meshes)
    if not vertices or sum(counts.values()) != vertices:
        raise ValueError("Incomplete vertex binding counts")
    fallback = counts["distance"] if mode in ("heat", "proxy") else 0
    threshold = job["max_fallback_fraction"]
    check = {"ok": threshold is None or fallback / vertices <= threshold, "counts": counts,
             "fractions": {name: n / vertices for name, n in counts.items()},
             "fallback_fraction": fallback / vertices, "max_fallback_fraction": threshold}
    if fixed:
        check["rigid_parts"] = fixed
    if freed and freed["pieces"]:
        check["free_of_arms"] = freed
    return {"binding": check, "vertices": vertices, "distance_vertices": counts["distance"],
            "heat_fallback": fallback, "proxy": proxy_info, "issues": issues}


def bend_check(meshes, bones):
    """How much of the bound skin comes apart when the joints bend, over all meshes of the figure."""
    from skin_bend import comes_apart

    index = {bone["name"]: i for i, bone in enumerate(bones)}
    points, triangles, weights, first = [], [], [], 0
    for obj in meshes:
        names = {group.index: index[group.name] for group in obj.vertex_groups if group.name in index}
        rows = np.zeros((len(obj.data.vertices), len(bones)))
        for i, vertex in enumerate(obj.data.vertices):
            for g in vertex.groups:
                if g.group in names:
                    rows[i, names[g.group]] = g.weight
        obj.data.calc_loop_triangles()
        points.append([v.co[:] for v in obj.data.vertices])
        triangles.append(np.array([t.vertices[:] for t in obj.data.loop_triangles], int).reshape(-1, 3) + first)
        weights.append(rows)
        first += len(rows)
    return comes_apart(np.concatenate(points), np.concatenate(triangles), np.concatenate(weights), bones)


def measure_targets(meshes, job, report):
    from deformation_scene import intersections
    bpy.context.view_layer.update()
    report["neutral_intersections"] = intersections(meshes)
    report["morph_targets"] = job["morph_report"]
    for row in report["morph_targets"]:
        row["full_intersections"] = intersections(meshes, row["name"])


def main(dest):
    job = json.loads((dest / "rig.json").read_text())
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    source = str(dest / "registered.glb") if job.get("morph_targets") else job["input"]
    bpy.ops.import_scene.gltf(filepath=source)
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not meshes:
        raise ValueError("Expected a static character mesh")
    if job.get("skeleton") == "existing":
        # Only inspect this import. The runner retains the original GLB streams.
        # The glTF importer may add an unskinned bone display mesh.
        meshes = [obj for obj in meshes if obj.data.shape_keys]
        if not meshes:
            raise ValueError("Imported skin has no morph targets")
        count = sum(len(obj.data.vertices) for obj in meshes)
        report = dict(vertices=count, heat_fallback=0, binding=dict(ok=True, preserved=True))
        measure_targets(meshes, job, report)
        (dest / "skeleton.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        return
    # Flatten node transforms on the imported copy only. Keep material slots and UVs.
    for obj in meshes:
        world = obj.matrix_world.copy()
        obj.parent = None
        if obj.data.users > 1:
            obj.data = obj.data.copy()
        obj.data.transform(world, shape_keys=True)
        if world.determinant() < 0:
            obj.data.flip_normals()
        obj.matrix_world.identity()
        obj.data.update()
    bpy.context.view_layer.update()
    points = np.array([tuple(v.co) for obj in meshes for v in obj.data.vertices])
    lo, hi = Vector(points.min(axis=0)), Vector(points.max(axis=0))
    if "template" in job:
        bones = job["template"]
    elif job["skeleton"] == "humanoid":
        bones = humanoid(lo, hi)
    else:
        bones = json.loads((dest / "prediction.json").read_text())
    rig = armature(bones, (hi - lo).length)
    report = bind(meshes, rig, job)
    report["bones"] = bones
    if job["skinning"] not in ("rigid", "island"):          # these part at the joints on purpose
        report["bend"] = bend_check(meshes, bones)
    if job.get("skeleton") == "humanoid":
        report["off_body"] = off_body(bones, meshes)
    if job.get("morph_targets"):
        measure_targets(meshes, job, report)
    (dest / "skeleton.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    if not report["binding"]["ok"]:
        return  # Preserve diagnostics for the runner, but never export a rejected skin.
    select(rig, *meshes)
    bpy.ops.export_scene.gltf(filepath=str(dest / "rigged.glb"), use_selection=True,
                              export_animations=False, export_attributes=True, export_all_influences=True, export_format="GLB")


if __name__ == "__main__":
    main(Path(sys.argv[sys.argv.index("--") + 1]))

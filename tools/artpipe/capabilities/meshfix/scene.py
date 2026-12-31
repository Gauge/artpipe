"""Weld, clean and close static meshes while keeping corner data such as UVs."""
import json
from pathlib import Path
import sys

import bmesh
import bpy
import numpy as np


def span(verts):
    return max(max(v.co[i] for v in verts) - min(v.co[i] for v in verts) for i in range(3))


def islands(bm):
    seen, found = set(), []
    for start in bm.verts:
        if start in seen:
            continue
        seen.add(start)
        group, stack = [], [start]
        while stack:
            v = stack.pop()
            group.append(v)
            for e in v.link_edges:
                other = e.other_vert(v)
                if other not in seen:
                    seen.add(other)
                    stack.append(other)
        found.append(group)
    return found


def borders(bm):
    """Simple closed loops of open edges, as vertices in order. One loop is one hole."""
    left = {e for e in bm.edges if e.is_boundary}
    loops = []
    while left:
        path, at = [], {}
        edge = next(iter(left))
        v = edge.verts[0]
        while True:
            if v in at:  # the walk came back: cut the closed part off
                loops.append(path[at[v]:])
                for old in path[at[v]:]:
                    del at[old]
                path = path[:len(path) - len(loops[-1])]
            step = next((e for e in v.link_edges if e in left), None)
            if step is None:
                break
            at[v] = len(path)
            path.append(v)
            left.remove(step)
            v = step.other_vert(v)
    return [loop for loop in loops if len(loop) > 2]


def colour_maps(obj):
    """Base colour pixels per material slot."""
    found = {}
    for i, slot in enumerate(obj.material_slots):
        nodes = slot.material.node_tree.nodes if slot.material and slot.material.node_tree else []
        shader = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
        link = shader and shader.inputs["Base Color"].links
        stack = [link[0].from_node] if link else []
        while stack:
            node = stack.pop()
            if node.type == "TEX_IMAGE" and node.image and node.image.size[0]:
                w, h = node.image.size
                pixels = np.empty(w * h * 4, dtype=np.float32)
                node.image.pixels.foreach_get(pixels)
                found[i] = pixels.reshape(h, w, 4)[:, :, :3]
                break
            stack.extend(x.from_node for pin in node.inputs for x in pin.links)
    return found


def typical(bm, corners, textures):
    """The rim corner whose colour is closest to the middle colour of the rim, and all colours of the rim."""
    layer = bm.loops.layers.uv.active
    if not layer or not all(c.face.material_index in textures for c in corners):
        return corners[0], []
    colours = []
    for corner in corners:
        image = textures[corner.face.material_index]
        u, v = corner[layer].uv
        colours.append(image[int(v % 1 * image.shape[0]) % image.shape[0], int(u % 1 * image.shape[1]) % image.shape[1]])
    middle = np.median(colours, axis=0)
    return corners[int(np.abs(np.array(colours) - middle).sum(axis=1).argmin())], colours


class Skin:
    """Finds a place on the texture where a whole patch fits, so that a filled hole gets the look of the surface around it."""
    GRID = 256

    def __init__(self, bm, textures):
        self.layer, self.textures, self.charts, self.scale = bm.loops.layers.uv.active, textures, {}, {}
        if not self.layer or len(bm.faces) > 200000:
            return
        sheets = self.sheets(bm)
        for slot, image in textures.items():
            faces = [f for f in bm.faces if f.material_index == slot and len(f.verts) == 3]
            if not faces:
                continue
            uv = np.array([[c[self.layer].uv[:] for c in f.loops] for f in faces])
            a, b = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
            flat, real = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2, np.array([f.calc_area() for f in faces])
            if flat.sum() <= 0:
                continue
            self.scale[slot] = float(np.sqrt(flat.sum() / real.sum()))  # texture widths per metre
            # Points all over the triangles tell which texels each connected sheet of the UV map covers.
            many = np.minimum(np.ceil(flat * self.GRID ** 2 * 8), 4000).astype(int) + 3
            at, rng = np.repeat(np.arange(len(faces)), many), np.random.default_rng(0)
            s, t = rng.random((2, len(at)))
            s, t = np.where(s + t > 1, 1 - s, s), np.where(s + t > 1, 1 - t, t)
            cell = np.floor((uv[at, 0] + a[at] * s[:, None] + b[at] * t[:, None]) * self.GRID).astype(int)
            inside = ((cell >= 0) & (cell < self.GRID)).all(axis=1)
            chart = np.zeros((self.GRID, self.GRID), int)
            chart[cell[inside, 1], cell[inside, 0]] = np.array([sheets[f] for f in faces])[at[inside]]
            rows = ((np.arange(self.GRID) + .5) / self.GRID * image.shape[0]).astype(int)
            columns = ((np.arange(self.GRID) + .5) / self.GRID * image.shape[1]).astype(int)
            broken = np.pad(chart == 0, (1, 0)).astype(float)
            broken[1:, 2:] += chart[:, 1:] != chart[:, :-1]
            broken[2:, 1:] += chart[1:] != chart[:-1]
            look = np.pad(image[rows][:, columns], ((1, 0), (1, 0), (0, 0))).astype(float)
            self.charts[slot] = broken.cumsum(0).cumsum(1), look.cumsum(0).cumsum(1)

    def sheets(self, bm):
        """A number for each face, the same where neighbours share their place on the texture."""
        found, count = {}, 0
        for first in bm.faces:
            if first in found:
                continue
            count += 1
            found[first], stack = count, [first]
            while stack:
                for corner in stack.pop().loops:
                    for other in corner.link_loops:
                        if other.face in found or other.face.material_index != first.material_index:
                            continue
                        pairs = ((corner, other.link_loop_next), (corner.link_loop_next, other))
                        if other.vert == corner.vert:
                            pairs = ((corner, other), (corner.link_loop_next, other.link_loop_next))
                        if all((p[self.layer].uv - q[self.layer].uv).length < 1e-5 for p, q in pairs):
                            found[other.face] = count
                            stack.append(other.face)
        return found

    def place(self, face, other, corners):
        """UV of each corner of the patch, or None. `other` is the typical corner of the rim."""
        slot = other.face.material_index
        if slot not in self.charts:
            return None
        face.normal_update()
        side = face.normal.orthogonal().normalized()
        up = face.normal.cross(side)
        middle = face.calc_center_median()
        flat = np.array([[(c.vert.co - middle).dot(side), (c.vert.co - middle).dot(up)] for c in face.loops])
        low, size = flat.min(0), max(np.ptp(flat, axis=0).max(), 1e-12)
        (broken, look), image = self.charts[slot], self.textures[slot]

        def window(table, n):
            return table[n:, n:] - table[:-n, n:] - table[n:, :-n] + table[:-n, :-n]
        rim = np.median(corners, axis=0)
        for share in (1, .7, .45):  # a crowded texture gives a smaller piece, which is then stretched
            n = int(np.ceil(size * self.scale[slot] * share * self.GRID)) + 1
            if n >= self.GRID:
                continue
            whole = window(broken, n) == 0
            if not whole.any():
                continue
            off = np.abs(window(look, n) / n ** 2 - rim).sum(axis=2)
            off[~whole] = np.inf
            y, x = np.unravel_index(off.argmin(), off.shape)
            if off[y, x] > .3:  # nothing of this size looks like the rim
                continue
            return ((flat - low) / size * (n - 1) + [x + .5, y + .5]) / self.GRID
        return None


def sheet_rim(loop):
    """Whether this is the outer edge of a flat sheet, such as a leaf or a roof tile, whose own faces lie inside it. That is no hole."""
    centre = sum((v.co for v in loop), loop[0].co * 0) / len(loop)
    edges = list(zip(loop, loop[1:] + loop[:1]))
    around = sum(((a.co - centre).cross(b.co - centre) for a, b in edges), centre * 0)
    if around.length < 1e-20:
        return False
    around.normalize()
    for a, b in edges:
        edge = next((e for e in a.link_edges if e.other_vert(a) is b), None)
        if not edge or not edge.link_faces:
            return False
        inward = edge.link_faces[0].calc_center_median() - (a.co + b.co) / 2
        if inward.dot(around.cross(b.co - a.co)) <= 0 or abs(inward.normalized().dot(around)) > .02:
            return False
    return True


def close(bm, limit, textures):
    """Fill each hole with the material of its rim and a piece of texture like it, or else one typical colour."""
    filled, skin = 0, None
    # A filled loop can leave a smaller one where two holes touched.
    for _ in range(4):
        count = 0
        for loop in borders(bm):
            if span(loop) > limit or sheet_rim(loop):
                continue
            near = {v: next(c for f in v.link_faces for c in f.loops if c.vert == v) for v in loop
                    if v.link_faces}
            if len(near) != len(loop):
                continue
            if lone := bm.faces.get(loop):
                bm.faces.remove(lone)  # a single triangle that touches the model only at corners
                continue
            skin = skin or Skin(bm, textures)
            face = bm.faces.new(loop)
            face.normal_update()
            if 2 * clashes([face]) > len(loop):
                face.normal_flip()
            count += 1
            other, colours = typical(bm, list(near.values()), textures)
            face.material_index = other.face.material_index
            for corner in face.loops:
                for layer in bm.loops.layers.uv.values():
                    corner[layer].uv = other[layer].uv
                for layers in (bm.loops.layers.color, bm.loops.layers.float_color):
                    for layer in layers.values():
                        corner[layer] = other[layer]
            # The rim can lie on many separate UV pieces, so the patch takes its texture from one whole piece elsewhere.
            spots = skin.place(face, other, colours) if colours else None
            for corner, spot in zip(face.loops, spots if spots is not None else ()):
                corner[skin.layer].uv = spot
            face.normal_update()
            bmesh.ops.triangulate(bm, faces=[face])
        filled += count
        if not count:
            break
    return filled


def clashes(faces):
    """How often two of these faces beside each other look to opposite sides."""
    return sum(len(e.link_loops) == 2 and e.link_loops[0].vert == e.link_loops[1].vert for e in {e for f in faces for e in f.edges})


def face_outward(bm):
    """Turn the faces of each piece outward. Where faces meet three to an edge no side is right: such a piece stays as it was."""
    for group in islands(bm):
        faces = list({f for v in group for f in v.link_faces})
        before, sides = clashes(faces), [f.normal.copy() for f in faces]
        bmesh.ops.recalc_face_normals(bm, faces=faces)
        if before < clashes(faces):
            bmesh.ops.reverse_faces(bm, faces=[f for f, side in zip(faces, sides) if f.normal.dot(side) < 0])


def restore_normals(mesh, name):
    """Shade the kept faces as before the repair. New faces are flat."""
    kept = np.empty(len(mesh.loops) * 3, dtype=np.float32)
    mesh.attributes[name].data.foreach_get("vector", kept)
    mesh.attributes.remove(mesh.attributes[name])
    kept = kept.reshape(-1, 3)
    for face in mesh.polygons:
        own = kept[face.loop_indices]
        if not own.any(axis=1).all():
            own[:] = face.normal
        elif own.sum(axis=0) @ np.array(face.normal) < 0:  # turned round
            own *= -1
        kept[face.loop_indices] = own
    mesh.normals_split_custom_set(kept)


def repair(obj, size, job, done):
    keep = None
    if not job["solid"] and not job["smooth"] and not job.get("max_triangles"):
        keep = obj.data.attributes.new("kept_normal", "FLOAT_VECTOR", "CORNER").name
        obj.data.attributes[keep].data.foreach_set("vector", np.array([n.vector[:] for n in obj.data.corner_normals], dtype=np.float32).ravel())
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=size * 1e-6)
    bmesh.ops.dissolve_degenerate(bm, edges=list(bm.edges), dist=size * 1e-6)
    seen, twice = set(), []
    for face in bm.faces:
        key = frozenset(face.verts)
        (twice.append(face) if key in seen else seen.add(key))
    done["double_faces"] += len(twice)
    bmesh.ops.delete(bm, geom=twice, context="FACES")
    # Faces inside the skin hang on edges that already have two neighbours.
    inner = [f for f in bm.faces if any(len(e.link_faces) > 2 for e in f.edges)
             and sum(len(e.link_faces) == 1 for e in f.edges) >= len(f.edges) - 1]
    done["stray_faces"] += len(inner)
    bmesh.ops.delete(bm, geom=inner, context="FACES")
    for group in islands(bm):
        if not any(v.link_faces for v in group) or span(group) < size * job["min_part"]:
            done["dropped_parts"] += any(v.link_faces for v in group)
            bmesh.ops.delete(bm, geom=group, context="VERTS")
    bmesh.ops.delete(bm, geom=[e for e in bm.edges if not e.link_faces], context="EDGES")
    if job["fill_holes"]:
        done["filled_holes"] += close(bm, size * job["max_hole"] * 1.001, colour_maps(obj))
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
    bm.normal_update()
    face_outward(bm)
    for _ in range(job["smooth"]):
        bmesh.ops.smooth_vert(bm, verts=list(bm.verts), factor=.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    bm.to_mesh(obj.data)
    bm.free()
    if obj.data.has_custom_normals:
        with bpy.context.temp_override(object=obj, active_object=obj):
            bpy.ops.mesh.customdata_custom_splitnormals_clear()
    if keep:
        restore_normals(obj.data, keep)


def modify(obj, kind, **values):
    mod = obj.modifiers.new(kind, kind)
    for key, value in values.items():
        setattr(mod, key, value)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)


def main(dest):
    job = json.loads((dest / "request.json").read_text())
    loose = job.get("min_part")
    job["min_part"] = .01 if loose is None else loose
    loose = .1 if loose is None else None
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=job["input"], merge_vertices=True)
    parts = [o for o in bpy.context.scene.objects if o.type == "MESH" and o.data.polygons]
    for obj in parts:  # world space, so sizes compare across parts
        obj.data = obj.data.copy()
        obj.data.transform(obj.matrix_world)
        if obj.matrix_world.is_negative:
            obj.data.flip_normals()
        obj.parent = None
        obj.matrix_world.identity()
    points = [v for o in parts for v in o.data.vertices]
    size = span(points)
    done = dict(double_faces=0, stray_faces=0, dropped_parts=0, filled_holes=0)
    if job["solid"]:
        bpy.ops.object.select_all(action="DESELECT")
        for obj in parts:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = parts[0]
        if len(parts) > 1:
            bpy.ops.object.join()
        parts = [bpy.context.view_layer.objects.active]
        repair(parts[0], size, dict(job, smooth=0, fill_holes=True, max_hole=1), done)
        # The colours are read back from here: the closed model before its surface is rebuilt.
        bpy.ops.export_scene.gltf(filepath=str(dest / "closed.glb"), use_selection=True, export_animations=False)
        parts[0].data.materials.clear()
        modify(parts[0], "REMESH", mode="VOXEL", voxel_size=size / job["resolution"], use_smooth_shade=True)
        # Pieces that touch are one now. What still floats free is a scrap, unless it is large.
        repair(parts[0], size, dict(job, min_part=job["min_part"] if loose is None else loose), done)
    else:
        for obj in parts:
            repair(obj, size, job, done)
    parts = [o for o in parts if o.data.polygons]
    count = sum(len(p.vertices) - 2 for o in parts for p in o.data.polygons)
    if job.get("max_triangles") and count > job["max_triangles"]:
        for obj in parts:
            modify(obj, "DECIMATE", ratio=job["max_triangles"] / count, use_collapse_triangulate=True)
    for obj in bpy.context.scene.objects:
        obj.select_set(obj in parts)
    (dest / "done.json").write_text(json.dumps(done))
    bpy.ops.export_scene.gltf(filepath=str(dest / "model.glb"), use_selection=True, export_animations=False)


if __name__ == "__main__":
    main(Path(sys.argv[sys.argv.index("--") + 1]))

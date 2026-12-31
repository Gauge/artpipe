"""Run in headless Blender via voxstack. Voxelize and Z-slice a GLB onto a 3D RGBA grid."""

import json
import math
from collections import deque
from pathlib import Path
import sys

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np


_RAY_DIRS = (
    Vector((1.0, 0.131, 0.073)).normalized(),
    Vector((0.073, 1.0, 0.131)).normalized(),
    Vector((0.131, 0.073, 1.0)).normalized(),
)


def _srgb_to_linear_rgb(arr):
    c = np.clip(np.asarray(arr, dtype=np.float32), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def _linear_to_srgb_u8(arr):
    lin = np.clip(np.asarray(arr, dtype=np.float32), 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1.0 / 2.4) - 0.055)
    return np.floor(np.clip(srgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


class _ImageCache:
    """Cache Blender image buffers as linear (H, W, 4) float32 arrays, with halved copies for coarse voxels."""

    def __init__(self):
        self._cache = {}
        self.spread = 0.0   # width of one voxel in UV units, set per sample

    def _level(self, key, buf, spread):
        """The copy whose texel is just under one voxel, so a fine pattern becomes its mean and not noise."""
        for level in range(1, int(math.log2(max(1.0, spread * max(buf.shape[:2])))) + 1):
            if (key, level) not in self._cache:
                h, w = buf.shape[0] // 2 * 2, buf.shape[1] // 2 * 2
                if min(h, w) < 2:
                    break
                self._cache[key, level] = (buf[0:h:2, 0:w:2] + buf[1:h:2, 0:w:2]
                                           + buf[0:h:2, 1:w:2] + buf[1:h:2, 1:w:2]) / 4
            buf = self._cache[key, level]
        return buf

    def sample(self, image, u, v, ext="REPEAT", zoom=1.0):
        if image is None or image.size[0] <= 0 or image.size[1] <= 0:
            return (1.0, 1.0, 1.0)
        key = image.name_full
        buf = self._cache.get(key)
        if buf is None:
            w, h = int(image.size[0]), int(image.size[1])
            flat = np.empty(w * h * 4, dtype=np.float32)
            image.pixels.foreach_get(flat)
            rgba = flat.reshape((h, w, 4))
            cs = getattr(image.colorspace_settings, "name", "sRGB")
            if cs in ("sRGB", ""):
                rgba = rgba.copy()
                rgba[:, :, :3] = _srgb_to_linear_rgb(rgba[:, :, :3])
            self._cache[key] = rgba
            buf = rgba
        buf = self._level(key, buf, self.spread * zoom)
        h, w = buf.shape[:2]
        if ext == "EXTEND" or ext == "CLIP":
            uu = min(max(float(u), 0.0), 1.0)
            vv = min(max(float(v), 0.0), 1.0)
        else:
            uu = float(u) % 1.0
            vv = float(v) % 1.0
        px = min(int(uu * w), w - 1)
        py = min(int(vv * h), h - 1)
        c = buf[py, px]
        return (float(c[0]), float(c[1]), float(c[2]))


def _eval_color_socket(socket, uv, vcol, img_cache, depth=0):
    """Evaluate common glTF shader node graphs to a linear (r, g, b) tuple."""
    if depth > 12 or socket is None:
        return (0.7, 0.7, 0.7)
    if not socket.is_linked:
        val = socket.default_value
        if hasattr(val, "__len__") and len(val) >= 3:
            return (float(val[0]), float(val[1]), float(val[2]))
        f = float(val)
        return (f, f, f)

    link = socket.links[0]
    node = link.from_node
    ntype = node.type

    if ntype == "TEX_IMAGE":
        u, v = uv
        zoom = 1.0
        vec_sock = node.inputs.get("Vector")
        if vec_sock is not None and vec_sock.is_linked:
            src = vec_sock.links[0].from_node
            if src.type == "MAPPING":
                loc = src.inputs["Location"].default_value
                rot = src.inputs["Rotation"].default_value
                scl = src.inputs["Scale"].default_value
                zoom = max(abs(scl[0]), abs(scl[1]))
                x, y = u * scl[0], v * scl[1]
                cz, sz = math.cos(rot[2]), math.sin(rot[2])
                u = x * cz - y * sz + loc[0]
                v = x * sz + y * cz + loc[1]
        return img_cache.sample(node.image, u, v, getattr(node, "extension", "REPEAT"), zoom)

    if ntype in ("VERTEX_COLOR", "ATTRIBUTE"):
        return vcol if vcol is not None else (1.0, 1.0, 1.0)

    if ntype == "RGB":
        c = node.outputs[0].default_value
        return (float(c[0]), float(c[1]), float(c[2]))

    if ntype == "VALUE":
        f = float(node.outputs[0].default_value)
        return (f, f, f)

    if ntype == "MIX" and getattr(node, "data_type", "RGBA") == "RGBA":
        fac_sock = node.inputs.get("Factor") or node.inputs[0]
        fac = _eval_scalar_socket(fac_sock, uv, vcol, img_cache, depth + 1)
        a_sock = node.inputs.get("A") or node.inputs[6]
        b_sock = node.inputs.get("B") or node.inputs[7]
        a = _eval_color_socket(a_sock, uv, vcol, img_cache, depth + 1)
        b = _eval_color_socket(b_sock, uv, vcol, img_cache, depth + 1)
        return _blend_rgb(getattr(node, "blend_type", "MIX"), fac, a, b)

    if ntype == "MIX_RGB":
        fac = _eval_scalar_socket(node.inputs[0], uv, vcol, img_cache, depth + 1)
        a = _eval_color_socket(node.inputs[1], uv, vcol, img_cache, depth + 1)
        b = _eval_color_socket(node.inputs[2], uv, vcol, img_cache, depth + 1)
        return _blend_rgb(getattr(node, "blend_type", "MIX"), fac, a, b)

    if ntype == "COMBINE_COLOR":
        r = _eval_scalar_socket(node.inputs[0], uv, vcol, img_cache, depth + 1)
        g = _eval_scalar_socket(node.inputs[1], uv, vcol, img_cache, depth + 1)
        b = _eval_scalar_socket(node.inputs[2], uv, vcol, img_cache, depth + 1)
        return (r, g, b)

    if ntype == "GAMMA":
        c = _eval_color_socket(node.inputs[0], uv, vcol, img_cache, depth + 1)
        g = _eval_scalar_socket(node.inputs[1], uv, vcol, img_cache, depth + 1)
        return tuple(max(x, 0.0) ** g for x in c)

    if ntype == "REROUTE" and node.inputs:
        return _eval_color_socket(node.inputs[0], uv, vcol, img_cache, depth + 1)

    for inp in node.inputs:
        if inp.type == "RGBA":
            return _eval_color_socket(inp, uv, vcol, img_cache, depth + 1)
    return (0.7, 0.7, 0.7)


def _eval_scalar_socket(socket, uv, vcol, img_cache, depth=0):
    if depth > 12 or socket is None:
        return 0.0
    if not socket.is_linked:
        return float(socket.default_value)
    c = _eval_color_socket(socket, uv, vcol, img_cache, depth + 1)
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def _blend_rgb(mode, fac, a, b):
    t = min(max(float(fac), 0.0), 1.0)
    if mode == "MULTIPLY":
        return tuple(a[i] * (1.0 - t) + (a[i] * b[i]) * t for i in range(3))
    if mode == "ADD":
        return tuple(a[i] + b[i] * t for i in range(3))
    if mode == "SCREEN":
        return tuple(a[i] * (1.0 - t) + (1.0 - (1.0 - a[i]) * (1.0 - b[i])) * t for i in range(3))
    return tuple(a[i] * (1.0 - t) + b[i] * t for i in range(3))


def _eval_material(mat, uv, vcol, img_cache):
    """Return linear (albedo_rgb, emission_rgb) for a Blender material."""
    if mat is None:
        return ((0.7, 0.7, 0.7), (0.0, 0.0, 0.0))
    tree = mat.node_tree if mat.node_tree is not None else None
    if tree is None:
        dc = mat.diffuse_color
        return ((float(dc[0]), float(dc[1]), float(dc[2])), (0.0, 0.0, 0.0))

    bsdf = next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None:
        base = _eval_color_socket(bsdf.inputs.get("Base Color"), uv, vcol, img_cache)
        emit_strength = _eval_scalar_socket(bsdf.inputs.get("Emission Strength"), uv, vcol, img_cache)
        if emit_strength > 0.0:
            ec = _eval_color_socket(bsdf.inputs.get("Emission Color"), uv, vcol, img_cache)
            emit = (ec[0] * emit_strength, ec[1] * emit_strength, ec[2] * emit_strength)
        else:
            emit = (0.0, 0.0, 0.0)
        return (base, emit)

    unlit = next((n for n in tree.nodes if n.type == "EMISSION"), None)
    if unlit is not None:
        strength = _eval_scalar_socket(unlit.inputs.get("Strength"), uv, vcol, img_cache)
        col = _eval_color_socket(unlit.inputs.get("Color"), uv, vcol, img_cache)
        val = (col[0] * strength, col[1] * strength, col[2] * strength)
        return ((0.0, 0.0, 0.0), val)

    dc = mat.diffuse_color
    return ((float(dc[0]), float(dc[1]), float(dc[2])), (0.0, 0.0, 0.0))


def _uv_per_length(points, uvs):
    """How far a step of length one on the triangle moves in UV space."""
    a, b, c = points
    area = (b - a).cross(c - a).length
    (u0, v0), (u1, v1), (u2, v2) = uvs
    flat = abs((u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0))
    return math.sqrt(flat / area) if area > 1e-20 else 0.0


def _barycentric(p, a, b, c):
    v0 = b - a
    v1 = c - a
    v2 = p - a
    d00 = v0.dot(v0)
    d01 = v0.dot(v1)
    d11 = v1.dot(v1)
    d20 = v2.dot(v0)
    d21 = v2.dot(v1)
    denom = d00 * d11 - d01 * d01
    if abs(denom) < 1e-18:
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w
    u = min(max(u, 0.0), 1.0)
    v = min(max(v, 0.0), 1.0)
    w = min(max(w, 0.0), 1.0)
    s = u + v + w
    if s <= 0.0:
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    return (u / s, v / s, w / s)


def _split_components(bm):
    """Split a triangulated bmesh into vertex-connected face groups for overlap-safe parity."""
    bm.faces.ensure_lookup_table()
    visited = set()
    groups = []
    for face in bm.faces:
        if face.index in visited:
            continue
        comp = []
        queue = deque([face])
        visited.add(face.index)
        while queue:
            cur = queue.popleft()
            comp.append(cur)
            for vert in cur.verts:
                for adj in vert.link_faces:
                    if adj.index not in visited:
                        visited.add(adj.index)
                        queue.append(adj)
        groups.append(comp)
    return groups


def _is_inside_bvh(bvh, point, eps):
    """Majority-vote 3-ray parity test against one connected component BVH."""
    inside_votes = 0
    for direction in _RAY_DIRS:
        hits = 0
        origin = point
        for _ in range(64):
            loc, _, _, _ = bvh.ray_cast(origin, direction)
            if loc is None:
                break
            hits += 1
            origin = loc + direction * eps
        if hits & 1:
            inside_votes += 1
            if inside_votes >= 2:
                return True
    return False


def _compute_voxel_ao(occ):
    """Compute soft 3D voxel ambient occlusion in [0.58, 1.0] from 26-neighborhood."""
    d, h, w = occ.shape
    padded = np.pad(occ.astype(np.float32), 1, mode="constant", constant_values=0.0)
    # Emphasize upper hemisphere neighbors (same slice + above) for grounded 2.5D readability.
    neigh = np.zeros((d, h, w), dtype=np.float32)
    weight_sum = 0.0
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                dist2 = dx * dx + dy * dy + dz * dz
                weight = (1.5 if dz > 0 else (1.0 if dz == 0 else 0.35)) / dist2
                neigh += weight * padded[1 + dz : 1 + dz + d, 1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
                weight_sum += weight
    occlusion = neigh / max(weight_sum, 1e-6)
    return np.clip(1.0 - 0.48 * occlusion, 0.55, 1.0)


def main(dest):
    job = json.loads((dest / "voxstack_job.json").read_text(encoding="utf-8"))
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=True)

    if "FINISHED" not in bpy.ops.import_scene.gltf(filepath=job["input"], disable_bone_shape=True):
        raise ValueError("Blender glTF importer could not read this asset")

    depsgraph = bpy.context.evaluated_depsgraph_get()
    parts = [o for o in bpy.context.scene.objects if o.type == "MESH" and o.data.polygons]
    if not parts:
        raise ValueError("The GLB contains no mesh objects")

    slice_w, slice_h = int(job["slice_w"]), int(job["slice_h"])
    slice_count = int(job["slices"])
    fit = job.get("fit", "fill")
    margin = int(job.get("margin", 1))
    fill_interior = bool(job.get("fill_interior", True))
    shading = job.get("shading", "lit")

    all_verts = []
    all_tris = []
    tri_meta = []  # (mat, (v0, v1, v2), (uv0, uv1, uv2), (c0, c1, c2) or None)
    comp_bvhs = []  # (bvh, lo_vec, hi_vec)

    for obj in parts:
        eval_obj = obj.evaluated_get(depsgraph)
        eval_mesh = eval_obj.to_mesh()
        if not eval_mesh.polygons:
            eval_obj.to_mesh_clear()
            continue

        mat_list = list(obj.data.materials)
        bm = bmesh.new()
        bm.from_mesh(eval_mesh)
        bm.transform(obj.matrix_world)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

        uv_layer = bm.loops.layers.uv.active
        col_layer = bm.loops.layers.color.active or bm.loops.layers.float_color.active
        col_is_srgb = False
        if col_layer is not None and eval_mesh.color_attributes:
            active_attr = eval_mesh.color_attributes.active_color or eval_mesh.color_attributes[0]
            col_is_srgb = getattr(active_attr, "data_type", "") == "BYTE_COLOR"

        # Add triangles to global lookup structures.
        base_offset = len(all_verts)
        for v in bm.verts:
            all_verts.append(v.co.copy())
        for f in bm.faces:
            loops = f.loops
            if len(loops) != 3:
                continue
            i0, i1, i2 = (base_offset + loops[0].vert.index,
                          base_offset + loops[1].vert.index,
                          base_offset + loops[2].vert.index)
            all_tris.append((i0, i1, i2))
            mat = mat_list[f.material_index] if 0 <= f.material_index < len(mat_list) else None
            uvs = (
                (float(loops[0][uv_layer].uv.x), float(loops[0][uv_layer].uv.y)),
                (float(loops[1][uv_layer].uv.x), float(loops[1][uv_layer].uv.y)),
                (float(loops[2][uv_layer].uv.x), float(loops[2][uv_layer].uv.y)),
            ) if uv_layer is not None else ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0))
            if col_layer is not None:
                vcols = []
                for lp in loops:
                    c = lp[col_layer]
                    rgb = (float(c[0]), float(c[1]), float(c[2]))
                    if col_is_srgb:
                        rgb = tuple(float(x) for x in _srgb_to_linear_rgb(rgb))
                    vcols.append(rgb)
                vcols = tuple(vcols)
            else:
                vcols = None
            tri_meta.append((mat, (loops[0].vert.co.copy(), loops[1].vert.co.copy(), loops[2].vert.co.copy()), uvs, vcols))

        if fill_interior:
            # glTF splits vertices along flat-shaded faces and UV seams; weld a copy
            # before splitting connected components so solid parity tests stay closed.
            bm_weld = bm.copy()
            bmesh.ops.remove_doubles(bm_weld, verts=bm_weld.verts[:], dist=1e-6)
            bm_weld.verts.ensure_lookup_table()
            bm_weld.faces.ensure_lookup_table()
            for comp_faces in _split_components(bm_weld):
                vmap = {}
                cverts = []
                ctris = []
                lo = Vector((float("inf"), float("inf"), float("inf")))
                hi = Vector((float("-inf"), float("-inf"), float("-inf")))
                for f in comp_faces:
                    if len(f.loops) != 3:
                        continue
                    idx3 = []
                    for lp in f.loops:
                        vi = lp.vert.index
                        mapped = vmap.get(vi)
                        if mapped is None:
                            mapped = len(cverts)
                            vmap[vi] = mapped
                            co = lp.vert.co.copy()
                            cverts.append(co)
                            lo.x = min(lo.x, co.x)
                            lo.y = min(lo.y, co.y)
                            lo.z = min(lo.z, co.z)
                            hi.x = max(hi.x, co.x)
                            hi.y = max(hi.y, co.y)
                            hi.z = max(hi.z, co.z)
                        idx3.append(mapped)
                    ctris.append(tuple(idx3))
                if ctris and (hi.x > lo.x or hi.y > lo.y or hi.z > lo.z):
                    comp_bvhs.append((BVHTree.FromPolygons(cverts, ctris), lo, hi))
            bm_weld.free()

        bm.free()
        eval_obj.to_mesh_clear()

    if not all_tris:
        raise ValueError("No mesh triangles found in the GLB")

    pts_np = np.array([(v.x, v.y, v.z) for v in all_verts], dtype=np.float64)
    if not np.isfinite(pts_np).all():
        raise ValueError("Nonfinite vertex coordinates in GLB")
    lo = pts_np.min(axis=0)
    hi = pts_np.max(axis=0)
    span = hi - lo
    if float(span.max()) <= 0.0:
        raise ValueError("Degenerate zero-size geometry in GLB")

    eff_w = max(1, slice_w - 2 * margin)
    eff_h = max(1, slice_h - 2 * margin)
    if fit == "cubic":
        step = max(
            float(span[0]) / eff_w,
            float(span[1]) / eff_h,
            float(span[2]) / slice_count if span[2] > 0 else 0.0,
        )
        dx = dy = dz = step
    else:
        dxy = max(float(span[0]) / eff_w, float(span[1]) / eff_h)
        if dxy <= 0.0:
            dxy = float(span[2]) / max(eff_w, eff_h)
        dz = float(span[2]) / slice_count if span[2] > 0 else dxy
        dx = dy = dxy

    cx = 0.5 * float(lo[0] + hi[0])
    cy = 0.5 * float(lo[1] + hi[1])
    z0 = float(lo[2])

    xs = cx + (np.arange(slice_w, dtype=np.float64) + 0.5 - 0.5 * slice_w) * dx
    # Top-down view (+X right, +Y up): row 0 is max Y, row H-1 is min Y.
    ys = cy + (0.5 * slice_h - 0.5 - np.arange(slice_h, dtype=np.float64)) * dy
    zs = z0 + (np.arange(slice_count, dtype=np.float64) + 0.5) * dz

    global_bvh = BVHTree.FromPolygons(all_verts, all_tris)
    hx, hy, hz = 0.5 * dx, 0.5 * dy, 0.5 * dz
    search_r = math.sqrt(hx * hx + hy * hy + hz * hz) * 1.06
    eps = max(min(dx, dy, dz) * 1e-4, 1e-6)

    # Pre-filter candidate voxels inside expanded global AABB using NumPy.
    pad_x, pad_y, pad_z = hx * 1.1, hy * 1.1, hz * 1.1
    x_mask = (xs >= lo[0] - pad_x) & (xs <= hi[0] + pad_x)
    y_mask = (ys >= lo[1] - pad_y) & (ys <= hi[1] + pad_y)
    z_mask = (zs >= lo[2] - pad_z) & (zs <= hi[2] + pad_z)

    occ = np.zeros((slice_count, slice_h, slice_w), dtype=bool)
    albedo = np.zeros((slice_count, slice_h, slice_w, 3), dtype=np.float32)
    emission = np.zeros((slice_count, slice_h, slice_w, 3), dtype=np.float32)
    normals = np.zeros((slice_count, slice_h, slice_w, 3), dtype=np.float32)

    img_cache = _ImageCache()
    x_indices = np.flatnonzero(x_mask).tolist()
    y_indices = np.flatnonzero(y_mask).tolist()
    z_indices = np.flatnonzero(z_mask).tolist()

    for iz in z_indices:
        vz = float(zs[iz])
        active_comps = [
            (cbvh, clo, chi) for cbvh, clo, chi in comp_bvhs if clo.z <= vz <= chi.z
        ] if fill_interior else []
        for iy in y_indices:
            vy = float(ys[iy])
            y_comps = [
                (cbvh, clo, chi) for cbvh, clo, chi in active_comps if clo.y <= vy <= chi.y
            ] if active_comps else []
            for ix in x_indices:
                vx = float(xs[ix])
                pt = Vector((vx, vy, vz))
                loc, normal, fidx, _ = global_bvh.find_nearest(pt, search_r)
                hit_surface = (
                    loc is not None
                    and abs(loc.x - vx) <= hx * 1.05
                    and abs(loc.y - vy) <= hy * 1.05
                    and abs(loc.z - vz) <= hz * 1.05
                )
                hit_inside = False
                if not hit_surface and y_comps:
                    for cbvh, clo, chi in y_comps:
                        if clo.x <= vx <= chi.x and _is_inside_bvh(cbvh, pt, eps):
                            hit_inside = True
                            break
                    if hit_inside:
                        loc, normal, fidx, _ = global_bvh.find_nearest(pt)

                if not (hit_surface or hit_inside) or loc is None or fidx is None:
                    continue

                occ[iz, iy, ix] = True
                mat, (v0, v1, v2), (uv0, uv1, uv2), vcols = tri_meta[fidx]
                b0, b1, b2 = _barycentric(loc, v0, v1, v2)
                u = b0 * uv0[0] + b1 * uv1[0] + b2 * uv2[0]
                v = b0 * uv0[1] + b1 * uv1[1] + b2 * uv2[1]
                vcol = (
                    (
                        b0 * vcols[0][0] + b1 * vcols[1][0] + b2 * vcols[2][0],
                        b0 * vcols[0][1] + b1 * vcols[1][1] + b2 * vcols[2][1],
                        b0 * vcols[0][2] + b1 * vcols[1][2] + b2 * vcols[2][2],
                    )
                    if vcols is not None
                    else None
                )
                img_cache.spread = _uv_per_length((v0, v1, v2), (uv0, uv1, uv2)) * min(dx, dy, dz)
                base_rgb, emit_rgb = _eval_material(mat, (u, v), vcol, img_cache)
                albedo[iz, iy, ix] = base_rgb
                emission[iz, iy, ix] = emit_rgb
                if normal is not None and normal.length > 0.0:
                    n = normal.normalized()
                    normals[iz, iy, ix] = (n.x, n.y, n.z)
                else:
                    normals[iz, iy, ix] = (0.0, 0.0, 1.0)

    occupied = int(occ.sum())
    if occupied == 0:
        raise ValueError("Voxelization produced zero occupied voxels; inspect mesh bounds or size")

    if shading == "lit":
        ao = _compute_voxel_ao(occ)
        key_dir = np.array([-0.42, -0.52, 0.74], dtype=np.float32)
        key_dir /= np.linalg.norm(key_dir)
        ndotl = np.clip(np.sum(normals * key_dir[None, None, None, :], axis=-1), 0.0, 1.0)
        hemi = 0.58 + 0.34 * (0.5 * (normals[:, :, :, 2] + 1.0))
        if slice_count > 1:
            z_grad = np.linspace(0.88, 1.06, slice_count, dtype=np.float32)[:, None, None]
        else:
            z_grad = np.ones((1, 1, 1), dtype=np.float32)
        light = (0.65 * hemi + 0.45 * ndotl) * ao * z_grad
        final_lin = albedo * light[:, :, :, None] + emission
    else:
        final_lin = albedo + emission

    rgba = np.zeros((slice_count, slice_h, slice_w, 4), dtype=np.uint8)
    rgba[:, :, :, :3] = _linear_to_srgb_u8(final_lin)
    rgba[occ, 3] = 255
    rgba[~occ] = 0

    np.save(dest / "voxels.npy", rgba)
    geo = {
        "bounds_min": [round(float(x), 6) for x in lo],
        "bounds_max": [round(float(x), 6) for x in hi],
        "bounds_size": [round(float(x), 6) for x in span],
        "voxel_size": [round(float(dx), 6), round(float(dy), 6), round(float(dz), 6)],
        "triangles": len(all_tris),
        "parts": len(parts),
        "components": len(comp_bvhs),
        "occupied_voxels": occupied,
    }
    (dest / "geometry.json").write_text(json.dumps(geo, indent=2, allow_nan=False) + "\n", encoding="utf-8")


main(Path(sys.argv[sys.argv.index("--") + 1]))

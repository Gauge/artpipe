"""Fuse several single-picture 3D meshes of one object into a closed mesh.

Aligns each mesh using its known camera angle, known sizes, and registered sheet outlines
(avoiding free 360-degree spin on symmetric objects), reports pre-join pairwise fit, and
supports three signed-distance-field joining modes without double walls:
  - best_angle: take each place from the mesh whose picture saw it most squarely, narrow SDF blend
  - median: voxelwise median SDF plus per-vertex disagreement map
  - carved: best_angle intersected with the visual hull allowed by all registered outlines
"""
import json
import math
import os
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import measure
import trimesh

WORKBENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(WORKBENCH.parent))
from capabilities.retexture import raster
from workbench.oneshot_common import (
    iou_error, load_mesh, load_sheet, normalized, render_masks, sheet_frame,
    sizes_in_metres, weld, working_view, worsened_views,
)
from workbench.sight import Sight, from_glb, to_glb


def _load_welded(path: Path) -> trimesh.Trimesh:
    mesh = load_mesh(path)
    return weld(mesh.vertices, mesh.faces)[0]


def _load_sheet(views_json: Path):
    return load_sheet(views_json)


def _project_glb(v_glb: np.ndarray, sight: Sight):
    xy, depth = sight.project(from_glb(v_glb))
    return xy[:, 0], xy[:, 1], depth


def _make_rot(yw: float, pt: float, rl: float) -> np.ndarray:
    ay, ap, ar = math.radians(yw), math.radians(pt), math.radians(rl)
    Ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(ap), -math.sin(ap)], [0, math.sin(ap), math.cos(ap)]])
    Rz = np.array([[math.cos(ar), -math.sin(ar), 0], [math.sin(ar), math.cos(ar), 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def _iou_err(m1: np.ndarray, m2: np.ndarray) -> float:
    return iou_error(m1, m2)


def align_known_camera(mesh: trimesh.Trimesh, src_view: dict, all_views: list[dict],
                       sizes_mm: list[float] | None = None,
                       doc_low: list[float] | None = None, doc_high: list[float] | None = None) -> tuple[np.ndarray, dict]:
    """Align a single-view mesh into the shared sheet frame using its known camera angle, sizes, and outlines."""
    v0 = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    v_u, _, _ = normalized(v0)

    cam_src = src_view["sight"]
    yaw0, pitch0 = float(cam_src.yaw), float(cam_src.pitch)

    target_ctr, target_scale = sheet_frame(all_views, doc_low, doc_high)
    target_ext = sizes_in_metres(sizes_mm)
    if target_ext is not None:
        target_scale = float(target_ext.max())
    tmasks = [working_view(vw, 192) for vw in all_views]
    pts_u, _ = trimesh.sample.sample_surface(
        trimesh.Trimesh(vertices=v_u, faces=f, process=False), 5000, seed=42)

    def eval_vec(vec, exact=False):
        dyw, dpt, drl, lsc, tx, ty, tz = vec
        R = _make_rot(yaw0 + dyw, dpt, drl)
        sc = math.exp(lsc)
        errs = []
        if exact:
            vp = ((v_u @ R.T) * sc) + np.array([tx, ty, tz])
            for vw, (ws, (w, h), tm) in zip(all_views, tmasks):
                x, y, _ = _project_glb(vp, vw["sight"])
                errs.append(_iou_err(tm, raster.silhouette(np.stack([x[f] * ws, y[f] * ws], axis=-1), (w, h))))
        else:
            qp = ((pts_u @ R.T) * sc) + np.array([tx, ty, tz])
            for vw, (ws, (w, h), tm) in zip(all_views, tmasks):
                x, y, _ = _project_glb(qp, vw["sight"])
                ix, iy = np.rint(x * ws).astype(np.int64), np.rint(y * ws).astype(np.int64)
                ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
                mr = np.zeros((h, w), dtype=bool)
                mr[iy[ok], ix[ok]] = True
                errs.append(_iou_err(tm, ndimage.binary_dilation(mr, iterations=1)))
        return float(np.mean(errs) + 0.3 * np.max(errs))

    # Test discrete generator-axis conventions:
    # (1) camera-frame generators (Pixal3D): front faces known_yaw (+ cardinal axis offset 0/90/180/270)
    # (2) canonicalizing generators (Kandinsky3D-geo): front already canonicalized to world 0 (+ 0/90/180/270)
    # Never runs unconstrained 360-degree spin on symmetric objects.
    pitch_inits = [0.0, -pitch0, pitch0] if abs(pitch0) > 5.0 else [0.0]
    yaw_inits = sorted({round((off) % 360.0, 2) for off in (0.0, 90.0, 180.0, 270.0, -yaw0, 90.0 - yaw0, 180.0 - yaw0, 270.0 - yaw0)})
    inits = []
    for y_conv in yaw_inits:
        for pt_init in pitch_inits:
            x0 = np.array([y_conv, pt_init, 0.0, math.log(target_scale), target_ctr[0], target_ctr[1], target_ctr[2]])
            inits.append((eval_vec(x0, False), x0))
    inits.sort(key=lambda item: item[0])
    nominal = np.array([-yaw0, 0., 0., math.log(target_scale), *target_ctr])
    initial = [nominal, *[row[1] for row in inits[:3]]]
    best_v, best_init = min((eval_vec(vec, True), i) for i, vec in enumerate(initial))
    best_init = initial[best_init]

    yw_anchor, pt_anchor = best_init[0], best_init[1]
    cur, cur_v = best_init.copy(), best_v
    steps = [
        np.array([5.0, 6.0, 4.0, 0.06, 0.03 * target_scale, 0.03 * target_scale, 0.03 * target_scale]),
        np.array([2.0, 2.5, 1.5, 0.025, 0.012 * target_scale, 0.012 * target_scale, 0.012 * target_scale]),
        np.array([0.8, 1.0, 0.6, 0.01, 0.005 * target_scale, 0.005 * target_scale, 0.005 * target_scale]),
    ]
    for st_v in steps:
        for _ in range(2):
            imp = False
            for j in range(len(cur)):
                for sgn in (-1.0, 1.0):
                    cand = cur.copy()
                    cand[j] += sgn * st_v[j]
                    if abs(cand[0] - yw_anchor) > 14.0 or abs(cand[1] - pt_anchor) > 18.0 or abs(cand[2]) > 14.0:
                        continue
                    val = eval_vec(cand, True)
                    if val < cur_v - 1e-4:
                        cur, cur_v, imp = cand, val, True
                        break
            if not imp:
                break

    exact_err = eval_vec(cur, True)
    dyw, dpt, drl, lsc, tx, ty, tz = cur
    v_al = ((v_u @ _make_rot(yaw0 + dyw, dpt, drl).T) * math.exp(lsc)) + np.array([tx, ty, tz])
    return v_al, {
        "source_view": src_view["name"], "known_yaw": round(yaw0, 2), "known_pitch": round(pitch0, 2),
        "residual_dyaw": round(float(dyw), 2), "applied_pitch": round(float(dpt), 2),
        "outline_err_pct": round(float(exact_err), 2),
    }


def _parity_axis(v_g: np.ndarray, faces: np.ndarray, shape: tuple[int, int, int], axis: int) -> np.ndarray:
    """Exact low-memory ray-casting inside/outside parity along `axis` via prefix-XOR."""
    u_ax, w_ax = [i for i in range(3) if i != axis]
    nu, nw, nd = shape[u_ax], shape[w_ax], shape[axis]
    # Irrational half-pixel offset prevents rays from landing exactly on triangle edges/vertices
    tri = v_g[faces]  # (F, 3, 3)
    tu, tw, td = tri[:, :, u_ax], tri[:, :, w_ax], tri[:, :, axis]
    u0 = np.maximum(0, np.floor(tu.min(axis=1) - 0.00013).astype(np.int32))
    u1 = np.minimum(nu - 1, np.ceil(tu.max(axis=1) - 0.00013).astype(np.int32))
    w0 = np.maximum(0, np.floor(tw.min(axis=1) - 0.00029).astype(np.int32))
    w1 = np.minimum(nw - 1, np.ceil(tw.max(axis=1) - 0.00029).astype(np.int32))
    valid = (u1 >= u0) & (w1 >= w0)
    if not valid.any():
        return np.zeros(shape, dtype=bool)
    tu, tw, td = tu[valid], tw[valid], td[valid]
    u0, u1, w0, w1 = u0[valid], u1[valid], w0[valid], w1[valid]

    parity = np.zeros((nu, nw, nd + 1), dtype=np.uint8)
    # Process in manageable chunks so RAM stays <50 MB even on 200k-face meshes
    du_all = (u1 - u0 + 1).astype(np.int64)
    dw_all = (w1 - w0 + 1).astype(np.int64)
    n_cand = du_all * dw_all
    order = np.argsort(n_cand)
    # Group triangles into batches of <= 250,000 candidate ray-triangle tests
    idx_pos = 0
    n_tri = len(order)
    while idx_pos < n_tri:
        end = idx_pos
        acc = 0
        while end < n_tri and (acc == 0 or acc + int(n_cand[order[end]]) <= 250000):
            acc += int(n_cand[order[end]])
            end += 1
        sel = order[idx_pos:end]
        idx_pos = end
        # Expand (u, w) candidate pairs for selected triangles
        du_s, dw_s = du_all[sel], dw_all[sel]
        cnt = du_s * dw_s
        tri_rep = np.repeat(sel, cnt)
        # Local offset within each triangle's (du, dw) box
        starts = np.cumsum(cnt) - cnt
        local = np.arange(len(tri_rep), dtype=np.int64) - np.repeat(starts, cnt)
        dw_rep = np.repeat(dw_s, cnt)
        lu = local // dw_rep
        lw = local % dw_rep
        gu = np.repeat(u0[sel], cnt) + lu
        gw = np.repeat(w0[sel], cnt) + lw

        px = gu.astype(np.float64) + 0.00013
        py = gw.astype(np.float64) + 0.00029
        ax, bx, cx = tu[tri_rep, 0], tu[tri_rep, 1], tu[tri_rep, 2]
        ay, by, cy = tw[tri_rep, 0], tw[tri_rep, 1], tw[tri_rep, 2]
        denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        ok_d = np.abs(denom) > 1e-12
        if not ok_d.any():
            continue
        px, py = px[ok_d], py[ok_d]
        ax, bx, cx = ax[ok_d], bx[ok_d], cx[ok_d]
        ay, by, cy = ay[ok_d], by[ok_d], cy[ok_d]
        denom = denom[ok_d]
        tri_rep, gu, gw = tri_rep[ok_d], gu[ok_d], gw[ok_d]

        b0 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / denom
        b1 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / denom
        b2 = 1.0 - b0 - b1
        hit = (b0 >= 0.0) & (b1 >= 0.0) & (b2 >= 0.0)
        if not hit.any():
            continue
        th = tri_rep[hit]
        zh = b0[hit] * td[th, 0] + b1[hit] * td[th, 1] + b2[hit] * td[th, 2]
        # Ray passes integer grid points 0..nd-1; crossing at zh flips parity for all iz > zh
        kz = np.clip(np.ceil(zh).astype(np.int32), 0, nd)
        np.bitwise_xor.at(parity, (gu[hit], gw[hit], kz), 1)

    ins = np.bitwise_xor.accumulate(parity[:, :, :nd], axis=2).view(bool)
    # Permute back from (u_ax, w_ax, axis) -> (0, 1, 2)
    perm = [0, 0, 0]
    perm[u_ax], perm[w_ax], perm[axis] = 0, 1, 2
    return np.transpose(ins, perm)


def _grid_batches(shape, lo, step):
    size = math.prod(shape)
    for start in range(0, size, 65536):
        rows = slice(start, min(start + 65536, size))
        coords = np.column_stack(np.unravel_index(np.arange(rows.start, rows.stop), shape))
        yield rows, lo + coords * step


def _mesh_sdf_grid(mesh, shape, lo, voxel):
    s_pts, _ = trimesh.sample.sample_surface(mesh, 60000, seed=42)
    tree = cKDTree(s_pts)
    distance = np.empty(math.prod(shape), dtype=np.float32)
    for rows, points in _grid_batches(shape, lo, voxel):
        distance[rows] = tree.query(points, workers=1)[0] / voxel

    v_g = (mesh.vertices - lo) / voxel
    votes = np.zeros(shape, dtype=np.uint8)
    for axis in range(3):
        votes += _parity_axis(v_g, mesh.faces, shape, axis)
    inside = votes >= 2
    support = ndimage.maximum_filter(inside, size=3)
    indices = np.clip(np.rint((s_pts - lo) / voxel).astype(int), 0, np.array(shape) - 1)
    unresolved = float(np.mean(~support[tuple(indices.T)]))
    distance = distance.reshape(shape)
    np.negative(distance, where=inside, out=distance)
    return distance, unresolved


def _hull_sdf_grid(shape, lo, voxel, all_views):
    hull = np.full(math.prod(shape), -np.inf, dtype=np.float32)
    for vw in all_views:
        cam, m = vw["sight"], vw["mask"]
        h, w = m.shape
        sdf2d = (ndimage.distance_transform_edt(~m) - ndimage.distance_transform_edt(m)) / (cam.scale * 1000 * voxel)
        for rows, points in _grid_batches(shape, lo, voxel):
            x, y, depth = _project_glb(points, cam)
            ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
            oob = (ix < 0) | (ix >= w) | (iy < 0) | (iy >= h)
            vals = sdf2d[np.clip(iy, 0, h - 1), np.clip(ix, 0, w - 1)]
            if cam.distance is not None:
                vals /= -depth
            np.maximum(hull[rows], np.where(oob, 1., vals), out=hull[rows])
    return hull.reshape(shape)


def _extract_shell(sdf_3d: np.ndarray, lo: np.ndarray, step: np.ndarray, out_glb: Path) -> dict:
    if not np.any(sdf_3d < 0):
        raise ValueError("field has no resolved interior at this grid resolution")
    padded = np.pad(sdf_3d, 1, mode="constant", constant_values=1.0)
    verts, faces, _, _ = measure.marching_cubes(padded, level=0.0, allow_degenerate=False)
    m = trimesh.Trimesh(vertices=verts.astype(float) - 1, faces=faces, process=False)
    if m.volume < 0:
        m.invert()
    m.vertices = m.vertices * step + lo
    plain = trimesh.visual.material.PBRMaterial(name="Surface", baseColorFactor=[200, 200, 200, 255], metallicFactor=0.0, roughnessFactor=0.78)
    m.visual = trimesh.visual.TextureVisuals(material=plain)
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    m.export(str(out_glb))
    counts = np.bincount(m.edges_unique_inverse)
    return {
        "glb": str(out_glb), "faces": int(len(m.faces)), "watertight": bool(m.is_watertight),
        "boundary_edges": int(np.count_nonzero(counts == 1)),
        "non_manifold_edges": int(np.count_nonzero(counts > 2)),
        "pieces": int(m.body_count), "euler": int(m.euler_number),
    }


def _angle_weight(sdf, mesh, view, lo, voxel):
    cam = view["sight"]
    cam_dir = to_glb(cam.back) * 1000
    gradients = np.gradient(sdf)
    magnitude = np.sqrt(sum(g * g for g in gradients))
    square = np.clip(sum(g * d for g, d in zip(gradients, cam_dir)) / np.maximum(magnitude, 1e-8), 0, 1)
    del gradients, magnitude
    scale, (w, h), _ = working_view(view, 220)
    xy, depth = cam.project(from_glb(mesh.vertices))
    _, _, _, zbuf = raster.fill(xy[mesh.faces] * scale, (w, h), depth[mesh.faces])
    visible = np.empty(sdf.size, dtype=bool)
    for rows, pts in _grid_batches(sdf.shape, lo, voxel):
        x, y, z = _project_glb(pts, cam)
        ix, iy = np.floor(x * scale).astype(int), np.floor(y * scale).astype(int)
        inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        front = zbuf[np.clip(iy, 0, h - 1), np.clip(ix, 0, w - 1)]
        slack = 3 * voxel * 1000
        if cam.distance is not None:
            slack = slack / cam.distance * z**2
        visible[rows] = inside & np.isfinite(front) & (z <= front + slack)
    weight = (0.04 + 0.96 * visible.reshape(sdf.shape)) * (0.05 + square**2)
    return np.exp(10.0 * ndimage.gaussian_filter(weight.astype(np.float32), sigma=1.4))


def fuse_meshes(views_json: Path, mesh_specs: list[tuple[str, Path]], out_dir: Path,
                mode: str = "all", sizes_mm: list[float] | None = None, grid_res: int = 144) -> dict:
    t0 = time.monotonic()
    out_dir = Path(out_dir)
    if not isinstance(grid_res, int) or not 24 <= grid_res <= 192:
        raise ValueError("grid-res must be between 24 and 192")
    if mode not in {"all", "best_angle", "median", "carved"}:
        raise ValueError(f"unknown fusion mode {mode!r}")
    if len(mesh_specs) < 2:
        raise ValueError("give at least two meshes to fuse")
    pairs = [(name, Path(path).resolve()) for name, path in mesh_specs]
    if len(pairs) != len(set(pairs)):
        raise ValueError("duplicate view and mesh pair")
    names = (
        ["fused_best_angle.glb", "fused_median.glb", "fused_carved.glb", "baseline_visual_hull.glb"]
        if mode == "all" else [f"fused_{mode}.glb"]
    )
    destinations = {(out_dir / name).resolve() for name in names}
    if any(path in destinations for _, path in pairs):
        raise ValueError("choose an output directory that leaves the source meshes intact")
    doc, views_map = _load_sheet(Path(views_json))
    all_views = list(views_map.values())
    targets = [working_view(view, 384)[2] for view in all_views]

    for vname, _ in pairs:
        if vname not in views_map:
            raise ValueError(f"view {vname!r} not in {views_json}")
    aligned, align_reports, inputs = [], [], []
    for vname, gp in pairs:
        m = _load_welded(Path(gp))
        if not m.is_watertight:
            raise ValueError(f"{gp} needs a closed mesh for solid fusion")
        v_al, info = align_known_camera(m, views_map[vname], all_views, sizes_mm=sizes_mm, doc_low=doc.get("low"), doc_high=doc.get("high"))
        masks = render_masks(v_al, m.faces, all_views)
        errors = [iou_error(t, r) for t, r in zip(targets, masks)]
        if max(errors) > 30.0:
            bad = all_views[int(np.argmax(errors))]["name"]
            raise ValueError(f"{gp} disagrees with reference view {bad!r} after alignment ({max(errors):.1f}% outline error)")
        m_al = trimesh.Trimesh(vertices=v_al, faces=m.faces.copy(), process=False)
        aligned.append((vname, views_map[vname], m_al))
        inputs.append((errors, masks))
        info.update(mesh=str(gp), worst_view_outline_pct=round(max(errors), 2))
        align_reports.append(info)
    best = min(range(len(inputs)), key=lambda i: (max(inputs[i][0]), np.mean(inputs[i][0])))
    baseline_errors, baseline_masks = inputs[best]

    bounds = np.vstack([m.bounds for _, _, m in aligned])
    lo, hi = bounds.min(axis=0), bounds.max(axis=0)
    ext_max = float((hi - lo).max())
    lo_g, hi_g = lo - 0.08 * ext_max, hi + 0.08 * ext_max

    pair_fit, pts_cache = [], []
    for i, (_, _, m) in enumerate(aligned):
        pts, _ = trimesh.sample.sample_surface(m, 8000, seed=42)
        pts_cache.append((i, pts, cKDTree(pts)))
    for i in range(len(pts_cache)):
        for j in range(i + 1, len(pts_cache)):
            db = np.concatenate([pts_cache[i][2].query(pts_cache[j][1], workers=1)[0], pts_cache[j][2].query(pts_cache[i][1], workers=1)[0]]) / ext_max * 100.0
            pair_fit.append({"pair": [i, j], "p50_pct": round(float(np.median(db)), 3),
                             "p95_pct": round(float(np.quantile(db, 0.95)), 3)})

    span = hi_g - lo_g
    voxel = float(span.max()) / float(grid_res)
    shape = tuple(int(math.ceil(s / voxel)) + 1 for s in span)
    step = np.array([voxel, voxel, voxel], dtype=np.float64)

    needs_median = mode in ("all", "median")
    needs_angles = mode != "median"
    if needs_median and len(aligned) * math.prod(shape) * 4 > 160 * 1024**2:
        raise ValueError("median fields would exceed 160 MiB. Reduce grid-res or use fewer meshes.")
    fields = np.empty((len(aligned), *shape), dtype=np.float32) if needs_median else None
    sdf_a = weighted = weights = None
    if needs_angles:
        weighted = np.zeros(shape, dtype=np.float32)
        weights = np.zeros(shape, dtype=np.float32)
    warnings = ["Fusion creates new geometry without source colours, UVs, materials or transparency."]
    if len(views_map) > 1 and len({name for name, _ in pairs}) == 1:
        warnings.append("All inputs use the same source view. There is no independent angle evidence from the meshes.")
    if len({path for _, path in pairs}) != len(pairs):
        warnings.append("A mesh path is repeated across view labels.")
    resolution_risk = False
    for i, (_, vw, m_al) in enumerate(aligned):
        sdf, unresolved = _mesh_sdf_grid(m_al, shape, lo_g, voxel)
        align_reports[i]["unresolved_surface_pct"] = round(100 * unresolved, 2)
        if unresolved > 0.001:
            resolution_risk = True
        if needs_median:
            fields[i] = sdf
        if needs_angles:
            weight = _angle_weight(sdf, m_al, vw, lo_g, voxel)
            weights += weight
            weight *= sdf
            weighted += weight
    if resolution_risk:
        warnings.append("Some input surface has no nearby interior voxels. Thin walls or small parts may be missing.")
    if needs_angles:
        np.divide(weighted, weights, out=weighted)
        sdf_a = weighted
        weights = None
    outputs = {}

    def extract(name, field):
        basename = "baseline_visual_hull.glb" if name == "visual_hull" else f"fused_{name}.glb"
        try:
            result = _extract_shell(field, lo_g, step, out_dir / basename)
        except ValueError as err:
            outputs[name] = {"status": "rejected", "accepted": False, "reasons": [str(err)]}
            return
        mesh = load_mesh(out_dir / basename)
        rendered = render_masks(mesh.vertices, mesh.faces, all_views)
        worse = worsened_views(targets, baseline_masks, rendered, outline_slack=2.0)
        best_input = aligned[best][2]
        topology_changed = (result["pieces"], result["euler"]) != (best_input.body_count, best_input.euler_number)
        flags = []
        if worse:
            flags.append("outline or opening agreement degraded against the best registered input in "
                         + ", ".join(all_views[i]["name"] for i in worse))
        if topology_changed:
            flags.append("boundary components or Euler characteristic changed from the best registered input")
        if not result["watertight"]:
            flags.append("output boundary is not watertight")
        if resolution_risk:
            flags.append("unresolved input surface at this grid resolution")
        result.update(status="review" if flags else "ready", accepted=not flags, reasons=flags,
                      worst_view_outline_pct=round(max(iou_error(t, r) for t, r in zip(targets, rendered)), 2))
        outputs[name] = result

    if mode in ("all", "best_angle"):
        extract("best_angle", sdf_a)
    if needs_median:
        # Compute median slices so partitioning does not copy the entire field stack.
        median = np.empty(shape, dtype=np.float32)
        for i in range(shape[0]):
            median[i] = np.median(fields[:, i], axis=0)
        extract("median", median)
        if outputs["median"].get("glb"):
            mb = load_mesh(Path(outputs["median"]["glb"]))
            vi = np.clip(np.rint((mb.vertices - lo_g) / voxel).astype(int), 0, np.array(shape) - 1)
            spread = np.std(fields[:, vi[:, 0], vi[:, 1], vi[:, 2]], axis=0)
            np.savez_compressed(out_dir / "median_disagreement.npz", vertices=mb.vertices,
                                disagree_pct=spread * (voxel / ext_max * 100))
        del fields, median
    if mode in ("all", "carved"):
        hull = _hull_sdf_grid(shape, lo_g, voxel, all_views)
        np.maximum(sdf_a, hull, out=sdf_a)
        extract("carved", sdf_a)
        if mode == "all":
            extract("visual_hull", hull)

    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "views_json": str(views_json), "n_inputs": len(mesh_specs), "grid_shape": list(shape),
        "voxel_mm": float(f"{voxel * 1000:.6g}"), "alignments": align_reports, "pre_join_pairwise_fit": pair_fit,
        "best_registered_input": best, "baseline_worst_view_outline_pct": round(max(baseline_errors), 2),
        "appearance": {"status": "discarded"}, "warnings": warnings,
        "outputs": outputs, "seconds": round(time.monotonic() - t0, 2),
    }
    (out_dir / "fusion_report.json").write_text(json.dumps(report, indent=2))
    return report

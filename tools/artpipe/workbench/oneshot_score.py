"""User-only scoring, camera solving, multi-seed choice and agreement for one-shot 3D meshes.

Uses only what a user has: candidate GLB(s), an RGBA cutout of the input picture, and an
optional monocular depth/normal prior computed from that same input picture.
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
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capabilities.retexture import raster
from workbench.oneshot_common import alpha_mask, load_mesh, normalized, weld


def load_merged_mesh(path: Path) -> trimesh.Trimesh:
    return load_mesh(path)


def normalize_mesh(m: trimesh.Trimesh):
    """Center at bounding-box midpoint and scale uniformly so max extent equals 1.0."""
    v = np.asarray(m.vertices, dtype=np.float64)
    vn, center, extent = normalized(v)
    faces = np.asarray(m.faces, dtype=np.int64)
    tri = vn[faces]
    if not np.any(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])):
        raise ValueError("mesh has no nonzero-area triangles")
    return vn, faces, center, extent


def cam_axes(yaw_deg: float, pitch_deg: float, roll_deg: float):
    """glTF Y-up camera axes: yaw=0 looks from +Z toward origin, pitch>0 is above."""
    a, e, r = math.radians(yaw_deg), math.radians(pitch_deg), math.radians(roll_deg)
    back = np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)], dtype=np.float64)
    right0 = np.array([math.cos(a), 0.0, -math.sin(a)], dtype=np.float64)
    up0 = np.cross(back, right0)
    cr, sr = math.cos(r), math.sin(r)
    return cr * right0 + sr * up0, cr * up0 - sr * right0, back


def project_points(pts: np.ndarray, yaw: float, pitch: float, roll: float,
                   scale_px: float, cx: float, cy: float, inv_dist: float):
    right, up, back = cam_axes(yaw, pitch, roll)
    px = pts @ right
    py = pts @ up
    pz = pts @ back
    persp = 1.0 / np.maximum(1.0 - inv_dist * pz, 0.15) if inv_dist > 1e-5 else 1.0
    return cx + scale_px * px * persp, cy - scale_px * py * persp, -pz * persp, (right, up, back)


def prepare_target(cutout_path: Path, depth_prior: Path | None = None, work_size: int = 384) -> dict:
    """Crop input RGBA cutout (and optional depth/normal .npz prior) into a centered square frame."""
    with Image.open(cutout_path) as im:
        alpha = alpha_mask(im, cutout_path)
        arr = np.asarray(im.convert("RGB"))
    ys, xs = np.nonzero(alpha)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    side = max(y1 - y0, x1 - x0)
    half = side / 2.0 + int(round(side * 0.14))
    box_side = max(16, int(round(2 * half)))
    box_x0 = int(round(0.5 * (x0 + x1) - box_side / 2))
    box_y0 = int(round(0.5 * (y0 + y1) - box_side / 2))

    def crop_resize(img_arr: np.ndarray, is_mask: bool = False):
        h, w = img_arr.shape[:2]
        shape = (box_side, box_side, img_arr.shape[2]) if img_arr.ndim == 3 else (box_side, box_side)
        canvas = np.zeros(shape, dtype=img_arr.dtype)
        sx0, sy0 = max(0, box_x0), max(0, box_y0)
        sx1, sy1 = min(w, box_x0 + box_side), min(h, box_y0 + box_side)
        if sx1 > sx0 and sy1 > sy0:
            canvas[sy0 - box_y0:sy1 - box_y0, sx0 - box_x0:sx1 - box_x0] = img_arr[sy0:sy1, sx0:sx1]
        if is_mask:
            pil = Image.fromarray((canvas > 0.5).astype(np.uint8) * 255, mode="L").resize((work_size, work_size), Image.NEAREST)
            return np.asarray(pil) > 127
        if img_arr.ndim == 2:
            return np.asarray(Image.fromarray(canvas.astype(np.float32), mode="F").resize((work_size, work_size), Image.BILINEAR), dtype=np.float32)
        return np.stack([
            np.asarray(Image.fromarray(canvas[..., c].astype(np.float32), mode="F").resize((work_size, work_size), Image.BILINEAR), dtype=np.float32)
            for c in range(img_arr.shape[2])
        ], axis=-1)

    rgb = crop_resize(arr) / 255.0
    mask = crop_resize(alpha.astype(np.float32), is_mask=True)
    da3_depth = da3_normals = None
    if depth_prior is not None:
        with np.load(depth_prior) as data:
            priors = {key: data[key] for key in ("depth", "normals") if key in data}
        if not priors:
            raise ValueError("prior needs a depth or normals array")
        for key, values in priors.items():
            shape = alpha.shape + ((3,) if key == "normals" else ())
            if values.shape != shape:
                raise ValueError(f"{key} prior dimensions must be {shape}")
            if not np.isfinite(values[alpha]).all():
                raise ValueError(f"{key} prior has non-finite foreground values")
            values[~alpha] = 0
        if "depth" in priors:
            da3_depth = crop_resize(priors["depth"])
        if "normals" in priors:
            da3_normals = crop_resize(priors["normals"])
            da3_normals /= (np.linalg.norm(da3_normals, axis=-1, keepdims=True) + 1e-8)

    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return {
        "size": work_size,
        "rgb": rgb,
        "gray": gray,
        "mask": mask,
        "da3_depth": da3_depth,
        "da3_normals": da3_normals,
        "crop_box": [box_x0, box_y0, box_side],
    }


def _splat_mask(x: np.ndarray, y: np.ndarray, size: int, close_iters: int = 1) -> np.ndarray:
    ix = np.rint(x).astype(np.int64)
    iy = np.rint(y).astype(np.int64)
    ok = (ix >= 0) & (ix < size) & (iy >= 0) & (iy < size)
    m = np.zeros((size, size), dtype=bool)
    m[iy[ok], ix[ok]] = True
    if close_iters > 0:
        m = ndimage.binary_dilation(m, iterations=close_iters)
        if close_iters > 1:
            m = ndimage.binary_erosion(m, iterations=close_iters - 1)
    return m


def _iou_loss(m1: np.ndarray, m2: np.ndarray) -> float:
    inter = int(np.logical_and(m1, m2).sum())
    union = int(np.logical_or(m1, m2).sum())
    return 1.0 - (inter / max(union, 1))


def _rim(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndimage.binary_erosion(mask, np.ones((3, 3), bool), border_value=0)


def _sym_rim_dist(m1: np.ndarray, m2: np.ndarray) -> tuple[float, float]:
    r1, r2 = np.argwhere(_rim(m1)), np.argwhere(_rim(m2))
    if len(r1) < 5 or len(r2) < 5:
        return 999.0, 999.0
    d1, _ = cKDTree(r2).query(r1, workers=1)
    d2, _ = cKDTree(r1).query(r2, workers=1)
    both = np.concatenate([d1, d2])
    return float(np.mean(both)), float(np.quantile(both, 0.95))


def smooth_vertex_normals(vn: np.ndarray, faces: np.ndarray) -> np.ndarray:
    a, b, c = vn[faces[:, 0]], vn[faces[:, 1]], vn[faces[:, 2]]
    cross = np.cross(b - a, c - a)
    total = np.zeros_like(vn)
    for k in range(3):
        np.add.at(total, faces[:, k], cross)
    length = np.linalg.norm(total, axis=1, keepdims=True)
    return np.where(length > 1e-12, total / np.where(length > 1e-12, length, 1.0), np.array([0.0, 1.0, 0.0]))


def _vertex_colors(mesh: trimesh.Trimesh) -> np.ndarray | None:
    try:
        vis = mesh.visual
        if vis.kind in ("vertex", "texture"):
            source = vis.to_color() if vis.kind == "texture" else vis
            vc = np.asarray(source.vertex_colors, dtype=np.float32)
            if vc.ndim == 2 and vc.shape[0] == len(mesh.vertices) and vc.shape[1] >= 3:
                rgb = vc[:, :3] / 255.0
                if float(np.std(rgb)) > 0.015:
                    return rgb
    except Exception:
        pass
    return None


def _render_exact(vn: np.ndarray, faces: np.ndarray, v_normals: np.ndarray,
                  v_colors: np.ndarray | None, params: tuple, size: int):
    yaw, pitch, roll, scale_px, cx, cy, inv_dist = params
    x, y, depth, (right, up, back) = project_points(vn, yaw, pitch, roll, scale_px, cx, cy, inv_dist)
    fid, bary, _, near_z = raster.fill(
        np.stack([x[faces], y[faces]], axis=-1), (size, size), depth[faces])
    mask = fid >= 0
    n_cam = np.zeros((size, size, 3), dtype=np.float32)
    rgb_ren = None
    if mask.any():
        fi = fid[mask]
        bw = bary[mask]
        nh = (
            v_normals[faces[fi, 0]] * bw[:, 0:1]
            + v_normals[faces[fi, 1]] * bw[:, 1:2]
            + v_normals[faces[fi, 2]] * bw[:, 2:3]
        )
        nh /= (np.linalg.norm(nh, axis=1, keepdims=True) + 1e-8)
        if inv_dist > 1e-5:
            # Perspective-correct depth is affine in inverse camera distance over a triangle.
            # The raster stores -z/(1-inv_dist*z), which is monotone in -z.
            near_z[mask] /= 1.0 - inv_dist * near_z[mask]
        n_cam[mask] = np.stack([nh @ right, nh @ up, nh @ back], axis=-1).astype(np.float32)
        if v_colors is not None:
            rgb_ren = np.zeros((size, size, 3), dtype=np.float32)
            rgb_ren[mask] = (
                v_colors[faces[fi, 0]] * bw[:, 0:1]
                + v_colors[faces[fi, 1]] * bw[:, 1:2]
                + v_colors[faces[fi, 2]] * bw[:, 2:3]
            ).astype(np.float32)
    return mask, near_z, n_cam, rgb_ren


def _view_metrics(tgt: dict, mask_ren: np.ndarray, depth_ren: np.ndarray,
                  n_cam: np.ndarray, rgb_ren: np.ndarray | None) -> dict:
    size = tgt["size"]
    m_tgt = tgt["mask"]
    ys, xs = np.nonzero(m_tgt)
    bbox_px = float(max(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1))

    iou_err = 100.0 * _iou_loss(m_tgt, mask_ren)
    rim_mean_px, rim_p95_px = _sym_rim_dist(m_tgt, mask_ren)
    holes_tgt = ndimage.binary_fill_holes(m_tgt) & ~m_tgt
    holes_ren = ndimage.binary_fill_holes(mask_ren) & ~mask_ren
    hole_err = 100.0 * float(np.logical_xor(holes_tgt, holes_ren).sum()) / max(float(m_tgt.sum()), 1.0)

    ov = m_tgt & mask_ren
    ov_er = ndimage.binary_erosion(ov, iterations=4)
    if ov_er.sum() < 40:
        ov_er = ndimage.binary_erosion(ov, iterations=1)
    if ov_er.sum() < 20:
        ov_er = ov

    # Visible internal edges
    gray = tgt["gray"]
    gx_i, gy_i = ndimage.sobel(gray, axis=1), ndimage.sobel(gray, axis=0)
    e_img = np.hypot(gx_i, gy_i)
    for ch in range(3):
        e_img = np.maximum(e_img, np.hypot(ndimage.sobel(tgt["rgb"][..., ch], axis=1), ndimage.sobel(tgt["rgb"][..., ch], axis=0)))

    d_fill = np.where(mask_ren, depth_ren, 0.0)
    d_span = max(float(np.percentile(depth_ren[ov], 98) - np.percentile(depth_ren[ov], 2)) if ov.any() else 1.0, 1e-4)
    e_depth = np.hypot(ndimage.sobel(d_fill, axis=1), ndimage.sobel(d_fill, axis=0)) / d_span
    e_norm = np.sqrt(sum(ndimage.sobel(n_cam[..., c], axis=1)**2 + ndimage.sobel(n_cam[..., c], axis=0)**2 for c in range(3)))
    e_mesh = np.maximum(e_depth * 0.5, e_norm * 0.35)

    if ov_er.sum() >= 30:
        ei_s = ndimage.gaussian_filter(e_img * ov_er, sigma=2.0)[ov_er]
        em_s = ndimage.gaussian_filter(e_mesh * ov_er, sigma=2.0)[ov_er]
        edge_cos = float(np.dot(ei_s / (np.linalg.norm(ei_s) + 1e-8), em_s / (np.linalg.norm(em_s) + 1e-8)))
        bi = (e_img > max(float(np.percentile(e_img[ov_er], 82)), 0.08)) & ov_er
        bm = (e_mesh > max(float(np.percentile(e_mesh[ov_er], 82)), 0.25)) & ov_er
        if bi.sum() >= 10 and bm.sum() >= 10:
            tol = max(3.0, 0.025 * bbox_px)
            ep = float((ndimage.distance_transform_edt(~bi)[bm] <= tol).mean())
            er = float((ndimage.distance_transform_edt(~bm)[bi] <= tol).mean())
            edge_f1 = 2 * ep * er / max(ep + er, 1e-6)
        else:
            edge_f1 = edge_cos
        edge_err = 1.0 - 0.5 * (edge_cos + edge_f1)
    else:
        edge_cos = edge_f1 = 0.0
        edge_err = 1.0

    # Analytical occlusion support
    if ov_er.sum() >= 30:
        occ = (e_depth > 0.35) & ov_er
        if occ.sum() >= 8:
            bi2 = (e_img > max(float(np.percentile(e_img[ov_er], 75)), 0.05)) & ov_er
            dt2 = ndimage.distance_transform_edt(~bi2) if bi2.any() else np.full((size, size), 99.0)
            occ_unsup = 100.0 * float((dt2[occ] > max(4.0, 0.03 * bbox_px)).mean())
        else:
            occ_unsup = 0.0
    else:
        occ_unsup = 50.0

    # Depth order vs optional monocular depth prior
    depth_spearman = depth_inv_pct = None
    depth_available = tgt["da3_depth"] is not None and np.ptp(tgt["da3_depth"][m_tgt]) > 0
    if depth_available:
        depth_inv_pct = 50.0
    if depth_available and ov_er.sum() >= 50:
        zm, zd = depth_ren[ov_er], tgt["da3_depth"][ov_er]
        step = max(1, len(zm) // 3000)
        zms, zds = zm[::step], zd[::step]
        rho = float(spearmanr(zms, zds).statistic) if np.ptp(zms) and np.ptp(zds) else 0.0
        depth_spearman = round(rho, 4)
        rng = np.random.default_rng(42)
        i1 = rng.integers(0, len(zms), size=min(4000, len(zms) * 4))
        i2 = rng.integers(0, len(zms), size=len(i1))
        dzd = zds[i1] - zds[i2]
        thr = 0.08 * float(np.percentile(zds, 95) - np.percentile(zds, 5) + 1e-6)
        vp = np.abs(dzd) > thr
        pair_order = (zms[i1[vp]] - zms[i2[vp]]) * dzd[vp]
        inv = float((pair_order < 0).mean() + 0.5 * (pair_order == 0).mean()) if len(pair_order) >= 20 else 0.5 * (1.0 - rho)
        coverage = np.count_nonzero(ov) / np.count_nonzero(m_tgt)
        depth_inv_pct = round(100.0 * (coverage * inv + (1 - coverage) * 0.5), 2)

    # Surface direction vs optional monocular normals + analytical shading fit
    nrm_deg = nrm_cos = None
    if tgt["da3_normals"] is not None:
        supported = np.linalg.norm(tgt["da3_normals"], axis=-1) > 0.5
        valid = ov_er & supported
        count = np.count_nonzero(supported & m_tgt)
        if count:
            nrm_deg = 90.0
            if valid.sum() >= 50:
                dots = np.clip(np.sum(n_cam[valid] * tgt["da3_normals"][valid], axis=-1), -1.0, 1.0)
                med_c = float(np.median(dots))
                nrm_cos = round(med_c, 4)
                coverage = np.count_nonzero(supported & ov) / count
                nrm_deg = round(float(coverage * np.degrees(np.arccos(med_c)) + (1 - coverage) * 90), 2)

    shading_corr = 0.0
    if ov_er.sum() >= 50:
        nm, yl = n_cam[ov_er], gray[ov_er]
        A = np.column_stack([np.ones(len(nm)), nm])
        w = np.ones(len(nm))
        coef = np.zeros(4)
        for _ in range(3):
            coef, *_ = np.linalg.lstsq(A * w[:, None], yl * w, rcond=None)
            res = np.abs(A @ coef - yl)
            w = 1.0 / np.maximum(1.0, res / (1.5 * (float(np.median(res)) + 1e-4)))
        pred = np.zeros((size, size), dtype=np.float32)
        pred[ov] = coef[0] + coef[1] * n_cam[ov, 0] + coef[2] * n_cam[ov, 1] + coef[3] * n_cam[ov, 2]
        pxg, pyg = ndimage.sobel(pred, axis=1)[ov_er], ndimage.sobel(pred, axis=0)[ov_er]
        ixg, iyg = gx_i[ov_er], gy_i[ov_er]
        den = float(np.sqrt(np.sum(pxg**2 + pyg**2) * np.sum(ixg**2 + iyg**2))) + 1e-8
        shading_corr = round(max(-1.0, min(1.0, float(np.sum(pxg * ixg + pyg * iyg)) / den)), 4)

    backfacing = round(100.0 * float((n_cam[ov, 2] < 0.05).mean()), 2) if ov.any() else 100.0
    rgb_l1 = round(float(np.mean(np.abs(rgb_ren[ov_er] - tgt["rgb"][ov_er]))), 4) if (rgb_ren is not None and ov_er.sum() >= 50) else None

    return {
        "outline_iou_err_pct": round(iou_err, 2),
        "outline_rim_mean_pct": round(100.0 * rim_mean_px / bbox_px, 2),
        "outline_rim_p95_pct": round(100.0 * rim_p95_px / bbox_px, 2),
        "outline_hole_err_pct": round(hole_err, 2),
        "edge_cos": round(edge_cos, 4),
        "edge_f1": round(edge_f1, 4),
        "edge_err": round(edge_err, 4),
        "occ_unsupported_pct": round(occ_unsup, 2),
        "depth_spearman": depth_spearman,
        "depth_order_err_pct": depth_inv_pct,
        "normal_da3_cos": nrm_cos,
        "normal_da3_err_deg": nrm_deg,
        "shading_grad_corr": shading_corr,
        "backfacing_pct": backfacing,
        "rgb_l1": rgb_l1,
    }


def solve_camera(vn: np.ndarray, faces: np.ndarray, v_normals: np.ndarray,
                 v_colors: np.ndarray | None, tgt: dict):
    pts_mid, _ = trimesh.sample.sample_surface(trimesh.Trimesh(vertices=vn, faces=faces, process=False), 16000, seed=42)
    pts_c = pts_mid[:4000]

    s_c, s_m, s_p = 80, 160, 192
    image = Image.fromarray(tgt["mask"].astype(np.uint8) * 255)

    def camera_mask(size):
        small = np.asarray(image.resize((size, size), Image.Resampling.BOX))
        mask = small > 127
        return mask if mask.any() else small > 0

    m_c, m_m, m_p = (camera_mask(size) for size in (s_c, s_m, s_p))
    yc, xc = np.nonzero(m_c)
    tcx_c, tcy_c = 0.5 * (xc.min() + xc.max()), 0.5 * (yc.min() + yc.max())
    tw_c, th_c = max(float(xc.max() - xc.min()), 1.0), max(float(yc.max() - yc.min()), 1.0)
    ym, xm = np.nonzero(m_m)
    tcx_m, tcy_m = 0.5 * (xm.min() + xm.max()), 0.5 * (ym.min() + ym.max())
    tw_m, th_m = max(float(xm.max() - xm.min()), 1.0), max(float(ym.max() - ym.min()), 1.0)

    coarse = []
    for pitch in (-10.0, 0.0, 12.0, 24.0, 36.0, 48.0, 60.0):
        for yaw in range(0, 360, 15):
            r, u, _ = cam_axes(yaw, pitch, 0.0)
            px, py = pts_c @ r, pts_c @ u
            sc = min(tw_c / max(float(px.max() - px.min()), 1e-6), th_c / max(float(py.max() - py.min()), 1e-6))
            cx = tcx_c - 0.5 * (px.min() + px.max()) * sc
            cy = tcy_c + 0.5 * (py.min() + py.max()) * sc
            loss = _iou_loss(m_c, _splat_mask(cx + px * sc, cy - py * sc, s_c, 1))
            coarse.append((loss, float(yaw), float(pitch), sc * (s_m / s_c), cx * (s_m / s_c), cy * (s_m / s_c)))
    coarse.sort(key=lambda r: r[0])

    seeds = []
    for row in coarse:
        if all(math.hypot(abs(((row[1] - s[1] + 180) % 360) - 180), row[2] - s[2]) >= 22.0 for s in seeds):
            seeds.append(row)
        if len(seeds) >= 5:
            break
    extras = []
    for row in seeds[:3]:
        _, yw, pt, sc, cx, cy = row
        for ya, pa in (((yw + 180.0) % 360.0, pt), (yw, -pt), (yw, 0.0), ((yw + 180.0) % 360.0, 0.0)):
            if abs(pa) <= 75.0 and all(math.hypot(abs(((ya - s[1] + 180) % 360) - 180), pa - s[2]) >= 14.0 for s in seeds + extras):
                extras.append((row[0], ya, pa, sc, cx, cy))
    seeds.extend(extras[:6])

    dt_m = ndimage.distance_transform_edt(~_rim(m_m))
    splat_close = 0 if float(m_m.mean()) < 0.08 else 1

    def mid_loss(vec):
        yw, pt, rl, lsc, dx, dy, idist = vec
        if abs(rl) > 35.0 or pt < -55.0 or pt > 85.0 or idist < 0.0 or idist > 0.55:
            return 2.0
        x, y, _, _ = project_points(pts_mid, yw, pt, rl, math.exp(lsc), tcx_m + dx, tcy_m + dy, idist)
        mr = _splat_mask(x, y, s_m, splat_close)
        rr = _rim(mr)
        if rr.sum() < 5:
            return 1.5
        return _iou_loss(m_m, mr) + 0.6 * float(dt_m[rr].mean()) / max(tw_m, th_m)

    scales = [
        np.array([8.0, 8.0, 4.0, 0.05, 3.0, 3.0, 0.06]),
        np.array([3.0, 3.0, 1.5, 0.02, 1.2, 1.2, 0.025]),
        np.array([1.0, 1.0, 0.6, 0.008, 0.5, 0.5, 0.01]),
    ]
    refined = []
    for _, yw, pt, sc, cx, cy in seeds:
        cur = np.array([yw, pt, 0.0, math.log(max(sc, 10.0)), cx - tcx_m, cy - tcy_m, 0.08], dtype=np.float64)
        cur_v = mid_loss(cur)
        for st_v in scales:
            for _ in range(2):
                imp = False
                for j in range(len(cur)):
                    for sgn in (-1.0, 1.0):
                        cand = cur.copy()
                        cand[j] += sgn * st_v[j]
                        v_c = mid_loss(cand)
                        if v_c < cur_v - 1e-5:
                            cur, cur_v, imp = cand, v_c, True
                            break
                if not imp:
                    break
        refined.append((float(cur_v), cur))
    refined.sort(key=lambda r: r[0])

    # Exact triangle silhouette polish on top 2 poses
    sc_p = s_p / float(s_m)

    def exact_sil_loss(vec):
        yw, pt, rl, lsc, dx, dy, idist = vec
        if abs(rl) > 35.0 or pt < -55.0 or pt > 85.0 or idist < 0.0 or idist > 0.55:
            return 2.0
        x, y, _, _ = project_points(vn, yw, pt, rl, math.exp(lsc) * sc_p, (tcx_m + dx) * sc_p, (tcy_m + dy) * sc_p, idist)
        return _iou_loss(m_p, raster.silhouette(np.stack([x[faces], y[faces]], axis=-1), (s_p, s_p)))

    for idx_r in range(min(2, len(refined))):
        cur = refined[idx_r][1].copy()
        cur_v = exact_sil_loss(cur)
        for st_v in (np.array([2.5, 2.5, 1.5, 0.04, 1.5, 1.5, 0.03]), np.array([0.8, 0.8, 0.5, 0.015, 0.5, 0.5, 0.012])):
            for j in range(len(cur)):
                for sgn in (-1.0, 1.0):
                    cand = cur.copy()
                    cand[j] += sgn * st_v[j]
                    v_c = exact_sil_loss(cand)
                    if v_c < cur_v - 1e-4:
                        cur, cur_v = cand, v_c
                        break
        refined[idx_r] = (cur_v, cur)

    scale_up = tgt["size"] / float(s_m)
    eval_vecs = [vec for _, vec in refined[:6]]
    if refined:
        v0 = refined[0][1]
        for dp in (-10.0, 10.0):
            vc = v0.copy()
            vc[1] = float(np.clip(vc[1] + dp, -50.0, 80.0))
            eval_vecs.append(vc)

    best_choice, best_key = None, float("inf")
    for vec in eval_vecs:
        yw, pt, rl, lsc, dx, dy, idist = vec
        params = (
            float(yw % 360.0), float(np.clip(pt, -50.0, 85.0)), float(np.clip(rl, -35.0, 35.0)),
            float(math.exp(lsc) * scale_up), float((tcx_m + dx) * scale_up), float((tcy_m + dy) * scale_up),
            float(np.clip(idist, 0.0, 0.55)),
        )
        mr, dr, nc, rr = _render_exact(vn, faces, v_normals, v_colors, params, tgt["size"])
        met = _view_metrics(tgt, mr, dr, nc, rr)
        tie = (
            (0.35 * met["depth_order_err_pct"] if met["depth_order_err_pct"] is not None else 0.0)
            + (0.18 * met["normal_da3_err_deg"] if met["normal_da3_err_deg"] is not None else 0.0)
            + 6.0 * met["edge_err"] + 3.0 * (1.0 - max(0.0, met["shading_grad_corr"]))
        )
        key = met["outline_iou_err_pct"] + 0.5 * met["outline_rim_p95_pct"] + tie
        if key < best_key:
            best_key, best_choice = key, (params, met)
    return best_choice


def measure_topology(vn: np.ndarray, faces: np.ndarray) -> dict:
    mw, _ = weld(vn, faces)
    edges = np.bincount(mw.edges_unique_inverse)
    boundary_edges = np.count_nonzero(edges == 1)
    non_manifold_edges = np.count_nonzero(edges > 2)
    labels = trimesh.graph.connected_component_labels(mw.face_adjacency, node_count=len(faces))

    tri = vn[faces]
    e0 = np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1)
    e1 = np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1)
    e2 = np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1)
    fa = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    areas = np.bincount(labels, weights=fa)
    floating_pct = 100.0 * (1.0 - areas.max() / areas.sum())
    # Inward-oriented closed cavity walls contribute no positive exterior volume.
    volumes = np.bincount(labels, weights=np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])))
    detached = (np.arange(len(areas)) != np.argmax(areas)) & (volumes >= 0)
    aspect = (np.maximum(np.maximum(e0, e1), e2) * (e0 + e1 + e2)) / np.maximum(4.0 * fa, 1e-14)
    degen_pct = 100.0 * float(((fa < 1e-10) | (aspect > 60.0)).mean())

    mn = trimesh.Trimesh(vertices=vn, faces=faces, process=False)
    pts, fids = trimesh.sample.sample_surface(mn, 800, seed=7)
    fn = mn.face_normals[fids]
    p05_t = p50_t = thin_pct = None
    if not boundary_edges and not non_manifold_edges and mw.is_winding_consistent:
        distances = []
        try:
            for i in range(0, len(pts), 16):
                points, normals = pts[i:i+16], fn[i:i+16]
                locs, ridx, _ = mn.ray.intersects_location(points - 1e-6 * normals, -normals, multiple_hits=False)
                distances.extend(np.linalg.norm(locs - points[ridx], axis=1))
        except ImportError:
            distances = []
        if len(distances) >= 30:
            dv = np.asarray(distances)
            p05_t = round(100.0 * float(np.quantile(dv, 0.05)), 3)
            p50_t = round(100.0 * float(np.median(dv)), 3)
            thin_pct = round(100.0 * float((dv < 0.004).mean()), 2)

    return {
        "faces": int(len(mw.faces)),
        "watertight": not (boundary_edges or non_manifold_edges),
        "boundary_edges": int(boundary_edges),
        "non_manifold_edges": int(non_manifold_edges),
        "pieces": int(len(areas)),
        "floating_area_pct": round(floating_pct, 3),
        "detached_positive_components": int(np.count_nonzero(detached)),
        "detached_positive_area_pct": round(100.0 * float(areas[detached].sum() / areas.sum()), 3),
        "degenerate_face_pct": round(degen_pct, 3),
        "p05_thickness_pct": p05_t,
        "p50_thickness_pct": p50_t,
        "thin_fin_pct": thin_pct,
    }


def composite_score(view: dict, topo: dict) -> dict:
    outline = 1.0 * view["outline_iou_err_pct"] + 0.6 * view["outline_rim_p95_pct"] + 0.8 * view["outline_hole_err_pct"]
    edge = 12.0 * view["edge_err"]
    shading = 0.10 * view["occ_unsupported_pct"] + 6.0 * (1.0 - max(0.0, view["shading_grad_corr"]))
    topo_pen = (
        min(8.0, 0.05 * topo["non_manifold_edges"])
        + 2.5 * min(3, topo["detached_positive_components"])
        + min(8.0, 0.60 * topo["detached_positive_area_pct"])
        + 0.4 * topo["degenerate_face_pct"]
    )
    cpu = outline + edge + shading + topo_pen
    da3 = (
        (0.45 * view["depth_order_err_pct"] if view["depth_order_err_pct"] is not None else 0.0)
        + (0.22 * view["normal_da3_err_deg"] if view["normal_da3_err_deg"] is not None else 0.0)
    )
    return {
        "blind_score": round(float(cpu + da3), 3),
        "blind_score_cpu": round(float(cpu), 3),
        "terms": {
            "outline": round(float(outline), 3),
            "edge": round(float(edge), 3),
            "depth_normal": round(float(da3), 3),
            "shading_occ": round(float(shading), 3),
            "topology": round(float(topo_pen), 3),
        },
    }


def score_try(glb_path: Path, cutout_path: Path, depth_prior: Path | None = None) -> dict:
    """Score one generated mesh using only the input cutout picture and optional depth prior."""
    tgt = prepare_target(Path(cutout_path), Path(depth_prior) if depth_prior else None, work_size=384)
    return _score_target(glb_path, tgt)


def _score_target(glb_path, tgt):
    t0 = time.monotonic()
    m = load_merged_mesh(Path(glb_path))
    vn, faces, center, extent = normalize_mesh(m)
    params, view = solve_camera(vn, faces, smooth_vertex_normals(vn, faces), _vertex_colors(m), tgt)
    topo = measure_topology(vn, faces)
    scores = composite_score(view, topo)
    issues = []
    if not topo["watertight"]:
        issues.append(f"open_mesh:{topo['boundary_edges']}_boundary_edges")
    if topo["pieces"] > 1:
        issues.append(f"separate_boundary_components:{topo['pieces']}")
    if view["outline_iou_err_pct"] > 10.0:
        issues.append(f"outline_mismatch:{view['outline_iou_err_pct']}pct")
    if view["outline_hole_err_pct"] > 1.5:
        issues.append(f"opening_mismatch:{view['outline_hole_err_pct']}pct")
    if topo["thin_fin_pct"] is not None and topo["thin_fin_pct"] > 8.0:
        issues.append(f"thin_fins:{topo['thin_fin_pct']}pct")
    return {
        "glb": str(glb_path),
        "camera": {
            "yaw": round(params[0], 2), "pitch": round(params[1], 2), "roll": round(params[2], 2),
            "scale_px": round(params[3], 2), "cx": round(params[4], 2), "cy": round(params[5], 2),
            "inv_dist": round(params[6], 4),
        },
        "norm_center": center.tolist(),
        "norm_extent": round(extent, 6),
        "view": view,
        "topology": topo,
        "issues": issues,
        **scores,
        "seconds": round(time.monotonic() - t0, 2),
    }


def _umeyama(src: np.ndarray, dst: np.ndarray):
    ms, md = src.mean(axis=0), dst.mean(axis=0)
    X, Y = src - ms, dst - md
    vs = float(np.sum(X * X) / len(src))
    if vs < 1e-12:
        return 1.0, np.eye(3), md - ms
    U, D, Vt = np.linalg.svd((Y.T @ X) / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    sc = float(np.clip(np.trace(np.diag(D) @ S) / vs, 0.2, 5.0))
    return sc, R, md - sc * (R @ ms)


def _align_unit_pts(src_pts: np.ndarray, ref_pts: np.ndarray, src_cam: dict | None, ref_cam: dict | None) -> np.ndarray:
    inits = []
    if src_cam and ref_cam:
        Rs = np.stack(cam_axes(src_cam["yaw"], src_cam["pitch"], src_cam["roll"]), axis=0)
        Rr = np.stack(cam_axes(ref_cam["yaw"], ref_cam["pitch"], ref_cam["roll"]), axis=0)
        inits.append(Rr.T @ Rs)
    for yw in range(0, 360, 30):
        a = math.radians(yw)
        inits.append(np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]))
    ref_tree = cKDTree(ref_pts)
    ss, rs = src_pts[:2000], ref_pts[:2000]
    best_c = sorted([(float(ref_tree.query(ss @ R.T, workers=1)[0].mean() + cKDTree(ss @ R.T).query(rs, workers=1)[0].mean()), i, R) for i, R in enumerate(inits)], key=lambda x: x[0])

    best_loss, best_M = float("inf"), np.eye(4)
    for _, _, R0 in best_c[:4]:
        s, R, t = 1.0, R0.copy(), np.zeros(3)
        for it in range(18):
            q = s * (src_pts @ R.T) + t
            d1, i1 = ref_tree.query(q, workers=1)
            d2, i2 = cKDTree(q).query(ref_pts, workers=1)
            kq = 0.85 if it < 12 else 0.95
            m1, m2 = d1 <= np.quantile(d1, kq), d2 <= np.quantile(d2, kq)
            s, R, t = _umeyama(np.vstack([src_pts[m1], src_pts[i2[m2]]]), np.vstack([ref_pts[i1[m1]], ref_pts[m2]]))
        q = s * (src_pts @ R.T) + t
        loss = float(np.median(ref_tree.query(q, workers=1)[0]) + np.median(cKDTree(q).query(ref_pts, workers=1)[0]))
        if loss < best_loss:
            best_loss = loss
            best_M = np.eye(4)
            best_M[:3, :3], best_M[:3, 3] = s * R, t
    return best_M


def agreement_map(ref_glb: Path, ref_cam: dict, others: list[tuple[Path, dict]], out_npz: Path | None = None) -> dict:
    """Measure per-point inter-seed disagreement (% of extent) on the chosen mesh."""
    vn_r, f_r, ctr_r, ext_r = normalize_mesh(load_merged_mesh(ref_glb))
    mr = trimesh.Trimesh(vertices=vn_r, faces=f_r, process=False)
    ref_pts, ref_fids = trimesh.sample.sample_surface(mr, 8000, seed=99)
    _, _, back = cam_axes(ref_cam["yaw"], ref_cam["pitch"], ref_cam["roll"])
    facing = (mr.face_normals[ref_fids] @ back) > 0.15

    dists = []
    method = "nearest_triangle"
    for o_glb, o_cam in others:
        vn_o, f_o, _, _ = normalize_mesh(load_merged_mesh(o_glb))
        if np.array_equal(vn_r, vn_o) and np.array_equal(f_r, f_o):
            dists.append(np.zeros(len(ref_pts)))
            continue
        other = trimesh.Trimesh(vertices=vn_o, faces=f_o, process=False)
        o_pts, _ = trimesh.sample.sample_surface(other, 6000, seed=99)
        M = _align_unit_pts(o_pts, ref_pts[:6000], o_cam, ref_cam)
        try:
            other.apply_transform(M)
            distances = np.concatenate([
                trimesh.proximity.closest_point(other, ref_pts[i:i+32])[1]
                for i in range(0, len(ref_pts), 32)
            ])
        except ImportError:
            method = "includes_sampled_upper_bounds"
            oa = (o_pts @ M[:3, :3].T) + M[:3, 3]
            distances = cKDTree(oa).query(ref_pts, workers=1)[0]
        dists.append(100.0 * distances)

    D = np.stack(dists, axis=0)
    med = np.median(D, axis=0)
    p90 = np.quantile(D, 0.90, axis=0)
    if out_npz is not None:
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_npz,
            points_orig=ref_pts * ext_r + ctr_r,
            points_norm=ref_pts.astype(np.float32),
            facing_cam=facing.astype(np.uint8),
            med_disagree_pct=med.astype(np.float32),
            p90_disagree_pct=p90.astype(np.float32),
        )
    return {
        "other_tries": len(others),
        "distance_method": method,
        "disagree_p50_pct": round(float(np.median(med)), 3),
        "disagree_p90_pct": round(float(np.quantile(med, 0.90)), 3),
        "high_agree_frac_lt1pct": round(float((med < 1.0).mean()), 3),
        "agreement_file": str(out_npz) if out_npz else None,
    }


def choose_best(cutout_path: Path, glb_paths: list[Path], out_dir: Path | None = None,
                depth_prior: Path | None = None) -> dict:
    """Score every try, choose the lowest blind score, and compute inter-seed agreement."""
    if not glb_paths:
        raise ValueError("give at least one candidate GLB")
    target = prepare_target(Path(cutout_path), depth_prior)
    scored, rejected = [], []
    for p in dict.fromkeys(Path(p).resolve() for p in glb_paths):
        try:
            scored.append(_score_target(p, target))
        except (OSError, ValueError, TypeError) as err:
            rejected.append({"glb": str(p), "error": str(err)})
    if not scored:
        raise ValueError("no usable candidates: " + "; ".join(f"{r['glb']}: {r['error']}" for r in rejected))
    ranked = sorted(scored, key=lambda r: r["blind_score"])
    best = ranked[0]
    agree = {}
    if len(ranked) > 1:
        ag_path = (Path(out_dir) / "agreement.npz") if out_dir else None
        agree = agreement_map(Path(best["glb"]), best["camera"], [(Path(r["glb"]), r["camera"]) for r in ranked[1:]], ag_path)
    result = {
        "chosen": best["glb"],
        "blind_score": best["blind_score"],
        "issues": best["issues"],
        "ranking": [{"glb": r["glb"], "blind_score": r["blind_score"], "outline_iou_err_pct": r["view"]["outline_iou_err_pct"],
                     "watertight": r["topology"]["watertight"], "pieces": r["topology"]["pieces"]} for r in ranked],
        "agreement": agree,
        "rejected": rejected,
        "details": ranked,
    }
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "choice.json").write_text(json.dumps(result, indent=2))
    return result

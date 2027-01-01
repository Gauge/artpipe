"""Post-generation correction for one-shot 3D meshes: register to known sizes/views,
round axially symmetric bodies where evidence supports it, bend contours to registered
outlines, and optionally project picture colours."""
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh

WORKBENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(WORKBENCH.parent))
from capabilities.retexture import raster
from workbench.oneshot_common import (
    iou_error, load_mesh, load_sheet, normalized, render_masks, sheet_frame,
    sizes_in_metres, working_view,
)
from workbench.sight import Sight, from_glb, to_glb

REVIEW_OUTLINE_ERROR = 10.0


def _load_views(views_json: Path):
    doc, views = load_sheet(views_json)
    return doc, list(views.values())


def _project_glb(v_glb: np.ndarray, sight: Sight):
    xy, depth = sight.project(from_glb(v_glb))
    return xy[:, 0], xy[:, 1], depth


def _make_rot(yw: float, pt: float, rl: float) -> np.ndarray:
    ay, ap, ar = math.radians(yw), math.radians(pt), math.radians(rl)
    Ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(ap), -math.sin(ap)], [0, math.sin(ap), math.cos(ap)]])
    Rz = np.array([[math.cos(ar), -math.sin(ar), 0], [math.sin(ar), math.cos(ar), 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def register_to_views(mesh: trimesh.Trimesh, views: list[dict], sizes_mm: list[float] | None = None,
                      doc_height: float | None = None, doc_low: list[float] | None = None,
                      doc_high: list[float] | None = None, *, allow_provisional=False) -> tuple[np.ndarray, dict]:
    v0 = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    v_unit, _, _ = normalized(v0)
    target_ctr, target_scale = sheet_frame(views, doc_low, doc_high)
    target_ext = sizes_in_metres(sizes_mm)
    if target_ext is not None:
        target_scale = float(target_ext.max())
    elif doc_low is not None and doc_high is not None:
        target_ext = np.asarray(doc_high) - np.asarray(doc_low)
    if target_ext is not None and (target_ext <= 0).any():
        target_ext = None
    nominal_vertices = v_unit * target_scale + target_ctr
    targets = [working_view(view, 192)[2] for view in views]
    nominal_errors = [iou_error(target, mask) for target, mask in
                      zip(targets, render_masks(nominal_vertices, f, views, work_size=192))]
    if max(nominal_errors) <= 2.5:
        return nominal_vertices, {"yaw": 0.0, "pitch": 0.0, "roll": 0.0,
                                  "reg_loss_pct": round(float(np.mean(nominal_errors) + 0.4 * max(nominal_errors)), 2)}
    tmasks = [working_view(vw, 192) for vw in views]
    pts_u, _ = trimesh.sample.sample_surface(
        trimesh.Trimesh(vertices=v_unit, faces=f, process=False), 6000, seed=42)

    def measured_pose(angles, rotated):
        lo, hi = rotated.min(axis=0), rotated.max(axis=0)
        span = hi - lo
        if target_ext is None or (span <= 0).any():
            return None
        sc = target_ext / span
        if sc.max() > 2.5 * sc.min():
            return None
        translation = target_ctr - (lo + span * .5) * sc
        return np.r_[angles, np.log(sc[1]), np.log(sc[0] / sc[1]), np.log(sc[2] / sc[1]), translation]

    def transform(points, vec):
        yw, pt, rl, lsy, sx_r, sz_r, tx, ty, tz = vec
        sc = np.exp([lsy + sx_r, lsy, lsy + sz_r])
        return ((points @ _make_rot(yw, pt, rl).T) * sc) + [tx, ty, tz]

    def eval_pose(vec, exact=False):
        points = from_glb(transform(v_unit if exact else pts_u, vec))
        errs = []
        for vw, (ws, (w, h), tm) in zip(views, tmasks):
            xy, _ = vw["sight"].project(points)
            if exact:
                mr = raster.silhouette(xy[f] * ws, (w, h))
            else:
                ix, iy = np.floor(xy * ws).astype(np.int64).T
                ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
                mr = np.zeros((h, w), dtype=bool)
                mr[iy[ok], ix[ok]] = True
                mr = ndimage.binary_dilation(mr, iterations=1)
            errs.append(iou_error(tm, mr))
        return float(np.mean(errs) + 0.4 * np.max(errs))

    uniform, axis_fit = [], []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Gimbal lock detected")
        cardinal = Rotation.create_group("O").as_euler("YXZ", degrees=True)
    orientations = [*cardinal, *((yw, pt, 0.0) for yw in range(0, 360, 15) for pt in (-20.0, 0.0, 15.0))]
    for yw, pt, rl in orientations:
        q0 = pts_u @ _make_rot(yw, pt, rl).T
        q_span = np.ptp(q0, axis=0)
        q_ctr = (q0.min(axis=0) + q0.max(axis=0)) * 0.5
        sy0 = target_scale / q_span.max()
        if doc_height and q_span[1] > 0:
            scale_y = doc_height / q_span[1]
            if 0.75 < scale_y / sy0 < 1.25:
                sy0 = scale_y
        vec = np.array([yw, pt, rl, math.log(sy0), 0., 0., *(target_ctr - q_ctr * sy0)])
        uniform.append((eval_pose(vec), vec))
        measured = measured_pose([yw, pt, rl], q0)
        if measured is not None:
            axis_fit.append((eval_pose(measured), measured))

    def refine(guesses, affine, start=()):
        distinct = [vec for vec in start if vec is not None]
        n_guesses = len(distinct) + (2 if affine else 4)
        for _, vec in sorted(guesses, key=lambda row: row[0]):
            if all(np.max(np.abs((vec[:3] - d[:3] + 180) % 360 - 180)) >= 15 for d in distinct):
                distinct.append(vec)
            if len(distinct) >= n_guesses:
                break
        change_ratio = 1.0 if affine else 0.0
        steps = [
            [8., 6., 4., 0.06, .03 * change_ratio, .03 * change_ratio, *([.03 * target_scale] * 3)],
            [3., 2.5, 2., .025, .018 * change_ratio, .018 * change_ratio, *([.012 * target_scale] * 3)],
            [1., 1., .8, .01, .008 * change_ratio, .008 * change_ratio, *([.005 * target_scale] * 3)],
        ]
        candidates = []

        def improve(cur, st_v, exact):
            cur_v = eval_pose(cur, exact)
            for _ in range(2):
                imp = False
                for j, step in enumerate(st_v):
                    if step == 0:
                        continue
                    for sgn in (-1., 1.):
                        cand = cur.copy()
                        cand[j] += sgn * step
                        if affine and np.ptp([cand[4], 0., cand[5]]) > math.log(2.5):
                            continue
                        val = eval_pose(cand, exact)
                        if val < cur_v - 1e-4:
                            cur, cur_v, imp = cand, val, True
                            break
                if not imp:
                    break
            return cur_v, cur

        for x0 in distinct:
            exact_x0 = eval_pose(x0, True)
            if exact_x0 <= 0.4:
                return exact_x0, x0
            candidates.append((exact_x0, x0))
            cur = x0
            for st_v in steps[:-1]:
                _, cur = improve(cur, st_v, False)
            candidates.append((eval_pose(cur, True), cur))
        candidates.sort(key=lambda row: row[0])
        polished = [improve(vec, steps[-1], True) for _, vec in candidates[:2]]
        return min(polished, key=lambda row: row[0])

    nominal = np.array([0., 0., 0., math.log(target_scale), 0., 0., *target_ctr])
    best_val, best_vec = refine(uniform, False)
    nominal_loss = eval_pose(nominal, True)
    if nominal_loss < best_val:
        best_val, best_vec = nominal_loss, nominal
    v_reg = transform(v_unit, best_vec)
    provisional = None
    if axis_fit:
        anchors = [measured_pose([0., 0., 0.], v_unit)]
        if np.max(np.abs((best_vec[:3] + 180) % 360 - 180)) >= 4:
            anchors.append(measured_pose(best_vec[:3], v_unit @ _make_rot(*best_vec[:3]).T))
        affine_loss, affine = refine(axis_fit, True, start=anchors)
        if affine_loss < best_val - 0.75:
            trial = transform(v_unit, affine)
            a = render_masks(v_reg, f, views, work_size=192)
            b = render_masks(trial, f, views, work_size=192)
            strict = _accept_masks(targets, a, b, registration=True)
            if strict or (allow_provisional and _accept_masks(targets, a, b, registration=True, allow_tradeoff=True)):
                if not strict:
                    provisional = best_vec.tolist()
                v_reg, best_val, best_vec = trial, affine_loss, affine
    yw, pt, rl, _, sx_r, sz_r, *_ = best_vec
    info = {"yaw": round(float(yw % 360), 2), "pitch": round(float(pt), 2),
            "roll": round(float(rl), 2), "reg_loss_pct": round(float(best_val), 2),
            "axis_scale_relative_to_y": [round(math.exp(sx_r), 3), 1., round(math.exp(sz_r), 3)]}
    if provisional is not None:
        yaw, pitch, roll, log_scale, _, _, *translate = provisional
        info["similarity_pose_before_axis_fit"] = {
            "angles": [yaw, pitch, roll], "scale": math.exp(log_scale), "translation": translate,
        }
    return v_reg, info


def detect_circular_evidence(views: list[dict]) -> dict:
    evidence = []
    for tv in [v for v in views if v["sight"].pitch >= 88.0 and v["sight"].distance is None]:
        m = tv["mask"]
        area = float(m.sum())
        if area < 100:
            continue
        m = ndimage.binary_fill_holes(m)
        rim = m & ~ndimage.binary_erosion(m, np.ones((3, 3), bool), border_value=0)
        ys, xs = np.nonzero(rim)
        rads = np.hypot(xs - float(xs.mean()), ys - float(ys.mean()))
        r_med = float(np.median(rads))
        rms_rel = float(np.sqrt(np.mean((rads - r_med) ** 2)) / max(r_med, 1.0))
        evidence.append((rms_rel, tv["name"]))
    if not evidence:
        return {"is_round": False, "basis": "no_axial_view_evidence"}
    rms, name = max(evidence)
    return {"is_round": bool(rms < 0.025), "basis": f"top_view:{name}", "rms_rel": round(rms, 4)}


def round_around_y(v: np.ndarray, faces: np.ndarray, views: list[dict], force_round: bool = False) -> tuple[np.ndarray, dict]:
    ev = detect_circular_evidence(views)
    if not (ev["is_round"] or force_round):
        return v.copy(), {"applied": False, "evidence": ev}

    # Select outward-facing wall vertices, leaving inward-facing cavity walls out of the trial.
    a, b, c = v[faces[:, 0]], v[faces[:, 1]], v[faces[:, 2]]
    cr = np.cross(b - a, c - a)
    vn_w = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn_w, faces[:, k], cr)
    ln = np.linalg.norm(vn_w, axis=1, keepdims=True)
    vn_w = np.divide(vn_w, ln, out=np.zeros_like(vn_w), where=ln > 0)

    side_views = [vw for vw in views if abs(vw["sight"].pitch) <= 2.0
                  and abs(vw["sight"].roll) <= 2.0 and vw["sight"].distance is None]
    if not force_round and not any(
        abs(a["sight"].back @ b["sight"].back) < 0.5 for a in side_views for b in side_views
    ):
        return v, {"applied": False, "evidence": ev, "skipped_reason": "need two transverse level views"}
    y_lo, y_hi = float(v[:, 1].min()), float(v[:, 1].max())
    n_bins = 96
    y_grid = np.linspace(y_lo, y_hi, n_bins)
    r_outline = np.full(n_bins, np.nan)
    if side_views:
        per_r = []
        for sv in side_views:
            cam, m = sv["sight"], sv["mask"]
            _, py, _ = _project_glb(np.column_stack([np.zeros(n_bins), y_grid, np.zeros(n_bins)]), cam)
            rs = np.full(n_bins, np.nan)
            for i, rf in enumerate(py):
                ri = int(round(rf))
                if 0 <= ri < m.shape[0]:
                    xs = np.flatnonzero(m[ri])
                    if len(xs) >= 4:
                        rs[i] = 0.5 * float(xs[-1] - xs[0]) / (cam.scale * 1000.0)
            per_r.append(rs)
        stack_r = np.stack(per_r, axis=0)
        valid_col = np.isfinite(stack_r).any(axis=0)
        if valid_col.any():
            r_med = np.full(n_bins, np.nan)
            r_min = np.full(n_bins, np.nan)
            r_med[valid_col] = np.nanmedian(stack_r[:, valid_col], axis=0)
            r_min[valid_col] = np.nanmin(stack_r[:, valid_col], axis=0)
            support = np.isfinite(stack_r).sum(axis=0) >= 2
            different = support & (np.max(np.where(np.isfinite(stack_r), stack_r, 0), axis=0) > 1.10 * r_min)
            if not force_round and different.sum() > 0.10 * support.sum():
                return v, {"applied": False, "evidence": ev, "skipped_reason": "side widths disagree"}
            r_outline = r_med

    mid_m = (v[:, 1] >= y_lo + 0.15 * (y_hi - y_lo)) & (v[:, 1] <= y_lo + 0.85 * (y_hi - y_lo))
    cx = float(0.5 * (v[mid_m, 0].min() + v[mid_m, 0].max())) if mid_m.any() else float(v[:, 0].mean())
    cz = float(0.5 * (v[mid_m, 2].min() + v[mid_m, 2].max())) if mid_m.any() else float(v[:, 2].mean())

    v_out = v.copy()
    dx, dz = v[:, 0] - cx, v[:, 2] - cz
    rad, ang = np.hypot(dx, dz), np.arctan2(dz, dx)
    if y_hi <= y_lo:
        return v, {"applied": False, "evidence": ev, "skipped_reason": "no height along rounding axis"}
    outward = (vn_w[:, 0] * dx + vn_w[:, 2] * dz) > 0.25 * rad
    bins = np.clip(np.rint((v[:, 1] - y_lo) / (y_hi - y_lo) * (n_bins - 1)).astype(int), 0, n_bins - 1)
    profile = []
    outward_ids = np.flatnonzero(outward)
    ordered = outward_ids[np.argsort(bins[outward_ids], kind="stable")]
    splits = np.r_[0, np.cumsum(np.bincount(bins[outward_ids], minlength=n_bins))]
    for b in range(n_bins):
        sel = ordered[splits[b]:splits[b + 1]]
        if len(sel) < 12:
            continue
        rb, ab = rad[sel], ang[sel]
        r_hi = float(np.quantile(rb, 0.85))
        if r_hi <= 0:
            continue
        r_tgt = float(r_outline[b]) if np.isfinite(r_outline[b]) and r_outline[b] > 0 else float(np.median(rb[rb > 0.75 * r_hi]))
        body = (rb >= 0.72 * r_tgt) & (rb <= 1.46 * r_tgt)
        if body.sum() < 12:
            continue
        th, r_b = ab[body], rb[body]
        X = np.column_stack([np.ones_like(th), np.cos(2 * th), np.sin(2 * th), np.cos(4 * th), np.sin(4 * th), np.cos(8 * th), np.sin(8 * th)])
        if np.unique(np.floor((th + np.pi) * (8 / np.pi))).size < 10:
            continue
        coeff = -np.linalg.lstsq(X, r_b, rcond=0.02)[0]
        coeff[0] += r_tgt
        profile.append((b, coeff, r_tgt))
    if not profile:
        return v, {"applied": False, "evidence": ev, "skipped_reason": "insufficient radial coverage"}
    stations = np.array([row[0] for row in profile])
    coefficients = np.stack([row[1] for row in profile])
    ys = (v[ordered, 1] - y_lo) / (y_hi - y_lo) * (n_bins - 1)
    near = np.searchsorted(stations, ys)
    gap = np.minimum(np.abs(ys - stations[np.clip(near, 0, len(stations) - 1)]),
                     np.abs(ys - stations[np.clip(near - 1, 0, len(stations) - 1)]))
    r_tgt = np.interp(ys, stations, [row[2] for row in profile])
    sel = (gap <= 2.) & (rad[ordered] >= 0.72 * r_tgt) & (rad[ordered] <= 1.46 * r_tgt)
    ids, ys = ordered[sel], ys[sel]
    th = ang[ids]
    basis = np.stack([np.ones_like(th), np.cos(2 * th), np.sin(2 * th), np.cos(4 * th),
                      np.sin(4 * th), np.cos(8 * th), np.sin(8 * th)], axis=1)
    delta = np.sum(basis * np.column_stack([np.interp(ys, stations, col) for col in coefficients.T]), axis=1)
    ratio = 1. + np.clip(delta / rad[ids], -.15, .15)
    v_out[ids, 0] = cx + dx[ids] * ratio
    v_out[ids, 2] = cz + dz[ids] * ratio
    moved = int(np.count_nonzero(np.abs(ratio - 1.) > 1e-6))
    return v_out, {"applied": moved > 0, "evidence": ev, "vertices_rounded": moved}


def _spread_displacement(vertices, displacement, weights, extent):
    """Interpolate a smooth spatial displacement so nearby walls move together."""
    voxel = extent / 36
    coords = (vertices - vertices.min(axis=0)) / voxel + 2
    shape = tuple(np.ceil(coords.max(axis=0)).astype(int) + 3)
    indices = np.ravel_multi_index(np.rint(coords).astype(int).T, shape)
    strength = np.minimum(weights, 3.0)
    support = np.bincount(indices, weights=strength, minlength=math.prod(shape)).reshape(shape)
    smooth = ndimage.gaussian_filter(support, sigma=1.35)
    floor = max(float(smooth.max()) * .015, 1e-9)
    field = []
    for dim in range(3):
        flow = np.bincount(indices, weights=strength * displacement[:, dim],
                           minlength=smooth.size).reshape(shape)
        flow = ndimage.gaussian_filter(flow, sigma=1.35) / np.maximum(smooth, floor)
        field.append(ndimage.map_coordinates(flow, coords.T, order=1, mode="nearest"))
    return np.column_stack(field)


def _accept_masks(targets, before, after, *, registration=False, allow_tradeoff=False):
    previous = np.array([iou_error(t, m) for t, m in zip(targets, before)])
    proposed = np.array([iou_error(t, m) for t, m in zip(targets, after)])
    gain = float(np.mean(previous - proposed))
    if gain <= 0.02 or proposed.max() > previous.max() + 0.15:
        return False
    # A registration may move an opening substantially in the image. Require
    # that it fit the sheet better; judge local shape edits against the prior fit.
    slack = min(2.0, 0.35 + 0.5 * gain) if registration else min(0.8, 0.35 + 0.5 * gain)
    if not allow_tradeoff and np.any(proposed > previous + slack):
        return False
    if allow_tradeoff and (proposed.max() >= min(30., previous.max() - 1.) or gain < 1.):
        return False
    for target, old, new in zip(targets, before, after):
        want = ndimage.binary_fill_holes(target) & ~target
        old_holes = ndimage.binary_fill_holes(old) & ~old
        new_holes = ndimage.binary_fill_holes(new) & ~new
        labels, count = ndimage.label(want)
        if count:
            areas = np.bincount(labels.ravel())
            old_missing = np.bincount(labels.ravel(), weights=old.ravel(), minlength=count + 1)
            new_missing = np.bincount(labels.ravel(), weights=new.ravel(), minlength=count + 1)
            if np.any(new_missing[1:] - old_missing[1:] > np.maximum(4, 0.12 * areas[1:])):
                return False
        if registration:
            continue
        labels, count = ndimage.label(old_holes)
        if not count:
            continue
        areas = np.bincount(labels.ravel())[1:]
        lost = np.bincount(labels.ravel(), weights=new.ravel(), minlength=count + 1)[1:]
        if np.any((areas >= 8) & (lost > np.maximum(4, .45 * areas))):
            # An interior opening may translate. Preserve a nearby overlapping
            # hole of comparable size; reject a filled-in one.
            new_labels, _ = ndimage.label(new_holes)
            sizes = np.bincount(new_labels.ravel())
            for hole in np.flatnonzero((areas >= 8) & (lost > np.maximum(4, .45 * areas))) + 1:
                overlap = new_labels[ndimage.binary_dilation(labels == hole, iterations=2)]
                nearby = np.unique(overlap[overlap > 0])
                if not len(nearby) or sizes[nearby].max() < .55 * areas[hole - 1]:
                    return False
        extra = np.count_nonzero(new_holes & ~want) - np.count_nonzero(old_holes & ~want)
        if extra > max(8, .003 * target.sum()):
            return False
    return True


def _strained_triangles(before, after, faces, edge_floor):
    """Mark triangles whose local strain or orientation would damage detail."""
    a, b = before, after[faces]
    ea, eb = a[:, [1, 2, 0]] - a, b[:, [1, 2, 0]] - b
    la, lb = np.linalg.norm(ea, axis=2), np.linalg.norm(eb, axis=2)
    strain = np.any((lb < 0.70 * la - edge_floor) | (lb > 1.40 * la + edge_floor), axis=1)
    na, nb = np.cross(ea[:, 0], ea[:, 1]), np.cross(eb[:, 0], eb[:, 1])
    area_sq = np.einsum("ij,ij->i", na, na)
    turned = np.einsum("ij,ij->i", na, nb) < 0.5 * area_sq
    return strain | (turned & (area_sq > edge_floor**4))


def _try_displacement(current, displacement, reference, faces, views, targets, masks, work_size,
                      initial_masks):
    """Backtrack a trial, pinning regions that reach the local strain limit."""
    triangles = reference[faces]
    edge_floor = float(np.ptp(reference, axis=0).max()) * 1e-7
    for fraction in (1., .5, .25, .125):
        motion = displacement * fraction
        for _ in range(4):
            candidate = current + motion
            strained = _strained_triangles(triangles, candidate, faces, edge_floor)
            if not strained.any():
                if not np.any(motion):
                    break
                rendered = render_masks(candidate, faces, views, work_size)
                if (_accept_masks(targets, masks, rendered) and
                    (initial_masks is masks or _accept_masks(targets, initial_masks, rendered))):
                    return candidate, rendered
                break
            motion[faces[strained]] = 0
    return current, masks


def bend_to_outlines(v: np.ndarray, faces: np.ndarray, views: list[dict],
                     n_iters: int = 12, work_size: int = 384, reference=None,
                     initial_masks=None) -> tuple[np.ndarray, dict]:
    v_cur = v.copy()
    ext_max = float((v_cur.max(axis=0) - v_cur.min(axis=0)).max())

    view_sdfs = []
    for vw in views:
        sc, (w, h), mr = working_view(vw, work_size)
        sdf = (ndimage.distance_transform_edt(~mr) - ndimage.distance_transform_edt(mr)).astype(np.float32)
        gy, gx = np.gradient(sdf)
        rim_pts = np.argwhere(mr & ~ndimage.binary_erosion(mr, np.ones((3, 3), bool), border_value=0))[:, ::-1].astype(np.float64)
        view_sdfs.append((vw, sc, w, h, mr, sdf, gx, gy, rim_pts, cKDTree(rim_pts) if len(rim_pts) >= 5 else None))

    targets = [row[4] for row in view_sdfs]
    cur_masks = render_masks(v_cur, faces, views, work_size)
    if reference is None:
        reference = v
    if initial_masks is None:
        initial_masks = cur_masks
    init_errs = [iou_error(t, m) for t, m in zip(targets, cur_masks)]
    max_step = 0.014 * ext_max

    for _ in range(n_iters):
        disp = np.zeros_like(v_cur)
        weight = np.zeros(len(v_cur), dtype=np.float64)
        for vw, sc, w, h, mr, sdf, gx, gy, rim_pts, rim_tree in view_sdfs:
            cam = vw["sight"]
            x, y, z = _project_glb(v_cur, cam)
            xs, ys = x * sc, y * sc
            fid = raster.nearest_faces(np.column_stack([xs, ys]), faces, z, (w, h))
            m_ren = fid >= 0
            px_per_m = np.full(len(v_cur), cam.scale * 1000.0 * sc)
            if cam.distance is not None:
                px_per_m *= -z
            right_g, up_g = to_glb(cam.right) * 1000.0, to_glb(cam.up) * 1000.0

            ix, iy = np.clip(np.rint(xs).astype(int), 0, w - 1), np.clip(np.rint(ys).astype(int), 0, h - 1)
            sv = sdf[iy, ix]
            in_frame = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
            outside = (sv > 0.5) & in_frame
            if outside.any():
                oi = np.flatnonzero(outside)
                gxv, gyv = gx[iy[oi], ix[oi]], gy[iy[oi], ix[oi]]
                gn = np.hypot(gxv, gyv) + 1e-6
                du, dv = -(sv[oi] * gxv / gn), -(sv[oi] * gyv / gn)
                disp[oi] += (du[:, None] * right_g[None, :] - dv[:, None] * up_g[None, :]) / px_per_m[oi, None]
                weight[oi] += 1.0

            rim_ren = m_ren & ~ndimage.binary_erosion(m_ren, np.ones((3, 3), bool), border_value=0)
            rec = rim_ren & mr
            if rec.any() and rim_tree is not None:
                fr = np.unique(fid[rec])
                fr = fr[fr >= 0]
                vr = np.unique(faces[fr].ravel())
                ins = vr[sv[vr] < -0.6]
                if len(ins):
                    q2 = np.column_stack([xs[ins], ys[ins]])
                    dr, ir = rim_tree.query(q2, workers=1)
                    ok = dr < 0.12 * max(w, h)
                    if ok.any():
                        iv = ins[ok]
                        d2 = rim_pts[ir[ok]] - q2[ok]
                        disp[iv] += 0.65 * (d2[:, 0:1] * right_g[None, :] - d2[:, 1:2] * up_g[None, :]) / px_per_m[iv, None]
                        weight[iv] += 0.65

        active = weight > 0
        if not active.any():
            break
        raw = np.zeros_like(v_cur)
        raw[active] = disp[active] / weight[active, None]
        mag = np.linalg.norm(raw, axis=1, keepdims=True)
        raw *= max_step / np.maximum(mag, max_step)
        sm = _spread_displacement(v_cur, raw, weight, ext_max)
        cand, masks = _try_displacement(v_cur, 0.75 * sm, reference, faces, views, targets,
                                       cur_masks, work_size, initial_masks)
        if cand is not v_cur:
            v_cur, cur_masks = cand, masks
            continue
        max_step *= 0.6
        if max_step < 0.0015 * ext_max:
            break

    fe = [iou_error(t, m) for t, m in zip(targets, cur_masks)]
    return v_cur, {
        "init_mean_iou_err_pct": round(float(np.mean(init_errs)), 2),
        "init_worst_iou_err_pct": round(float(max(init_errs)), 2),
        "final_mean_iou_err_pct": round(float(np.mean(fe)), 2),
        "final_worst_iou_err_pct": round(float(max(fe)), 2),
    }


def _blender_smart_uv(in_glb: Path, out_glb: Path) -> bool:
    """Use portable Blender (1 thread) Smart UV Project for a non-overlapping UV atlas."""
    try:
        from workbench import closed
        bl = closed.blender()
    except Exception:
        return False
    if not bl.is_file():
        return False
    script = (
        "import bpy, math, sys\n"
        "argv = sys.argv[sys.argv.index('--') + 1:]\n"
        "src, dst = argv[0], argv[1]\n"
        "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        "bpy.ops.import_scene.gltf(filepath=src)\n"
        "objs = [o for o in bpy.context.scene.objects if o.type == 'MESH']\n"
        "for o in objs:\n"
        "    bpy.context.view_layer.objects.active = o\n"
        "    o.select_set(True)\n"
        "    bpy.ops.object.mode_set(mode='EDIT')\n"
        "    bpy.ops.mesh.select_all(action='SELECT')\n"
        "    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.008, area_weight=0.6)\n"
        "    bpy.ops.object.mode_set(mode='OBJECT')\n"
        "    o.select_set(False)\n"
        "bpy.ops.export_scene.gltf(filepath=dst, export_format='GLB', export_normals=True, export_texcoords=True)\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", dir=in_glb.parent, delete=False) as tf:
        tf.write(script)
        sc_path = Path(tf.name)
    try:
        env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        p = subprocess.run(
            [str(bl), "--background", "--factory-startup", "-t", "1", "--python-exit-code", "1",
             "--python", str(sc_path), "--", str(in_glb), str(out_glb)],
            capture_output=True, text=True, env=env,
        )
        return p.returncode == 0 and out_glb.exists() and out_glb.stat().st_size > 200
    except Exception:
        return False
    finally:
        sc_path.unlink(missing_ok=True)


def export_uv_glb(v: np.ndarray, faces: np.ndarray, out_glb: Path) -> bool:
    unit, _, _ = normalized(v)
    vn = trimesh.Trimesh(vertices=unit, faces=faces, process=False).vertex_normals
    try:
        import xatlas
        vm, idx, uvs = xatlas.parametrize(unit.astype(np.float32), faces.astype(np.uint32))
    except (ImportError, RuntimeError, ValueError):
        raw_p = out_glb.with_suffix(".raw.glb")
        try:
            trimesh.Trimesh(vertices=v, faces=faces, vertex_normals=vn, process=False).export(raw_p, include_normals=True)
            return _blender_smart_uv(raw_p, out_glb)
        finally:
            raw_p.unlink(missing_ok=True)
    mesh = trimesh.Trimesh(
        vertices=v[vm], faces=idx, vertex_normals=vn[vm], process=False,
        visual=trimesh.visual.TextureVisuals(uv=uvs),
    )
    mesh.export(out_glb, include_normals=True)
    return True


def _export_source_parts(parts, vertices, path):
    scene = trimesh.Scene()
    offset = 0
    for source in parts:
        part = source.copy()
        part.vertices = vertices[offset:offset + len(source.vertices)]
        offset += len(source.vertices)
        if part.visual.kind == "face":
            indices = part.faces.reshape(-1)
            colours = np.repeat(part.visual.face_colors, 3, axis=0)
            part = trimesh.Trimesh(
                vertices=part.vertices[indices], faces=np.arange(len(indices)).reshape(-1, 3),
                vertex_colors=colours, metadata=source.metadata, process=False,
            )
        if part.visual.kind == "vertex" and np.any(part.visual.vertex_colors[:, 3] < 255):
            colours = part.visual.vertex_colors.copy()
            part.visual = trimesh.visual.TextureVisuals(
                material=trimesh.visual.material.PBRMaterial(alphaMode="BLEND"))
            part.visual.vertex_attributes["color"] = colours
        scene.add_geometry(part, node_name=source.metadata["node"], geom_name=source.metadata["name"])
    scene.export(path, include_normals=True)


def _has_transparency(parts):
    for part in parts:
        visual = part.visual
        if visual.kind in ("vertex", "face"):
            colours = visual.vertex_colors if visual.kind == "vertex" else visual.face_colors
            if np.any(colours[:, 3] < 255):
                return True
        if visual.kind == "texture":
            mat = visual.material
            if getattr(mat, "alphaMode", None) in ("BLEND", "MASK") or mat.main_color[3] < 255:
                return True
            image = getattr(mat, "image", None)
            if image is not None and ("A" in image.getbands() or "transparency" in image.info):
                if image.convert("RGBA").getchannel("A").getextrema()[0] < 255:
                    return True
    return False


def _run_tool(cmd: list[str]) -> tuple[int, str]:
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    return p.returncode, (p.stdout + "\n" + p.stderr).strip()


def _parse_json(txt: str):
    i = txt.find("{")
    if i >= 0:
        try:
            return json.loads(txt[i:])
        except Exception:
            pass
    return {"raw": txt[-250:]}


def correct_mesh(glb_path: Path, views_json: Path, out_dir: Path, sizes_mm: list[float] | None = None,
                 force_round: bool = False, project_colour: bool = True, tex_size: int = 1024) -> dict:
    t0 = time.monotonic()
    out_dir = Path(out_dir)
    doc, views = _load_views(Path(views_json))
    if project_colour and not 16 <= tex_size <= 4096:
        raise ValueError("tex-size must be between 16 and 4096")
    m, parts, weld_map = load_mesh(Path(glb_path), keep_parts=True)
    faces = np.asarray(m.faces, dtype=np.int64)

    v_reg, reg = register_to_views(m, views, sizes_mm=sizes_mm, doc_height=doc.get("height"),
                                  doc_low=doc.get("low"), doc_high=doc.get("high"), allow_provisional=True)
    targets = [working_view(view, 384)[2] for view in views]
    base = render_masks(v_reg, faces, views)
    start = [iou_error(t, m) for t, m in zip(targets, base)]
    fit_ok = max(start) <= 30.0
    result, final_masks = v_reg, base
    rnd = {"applied": False, "skipped_reason": "geometry within the outline tolerance"}
    if not fit_ok:
        rnd["skipped_reason"] = "registration disagrees with the sheet"
    elif max(start) > 2.5 or force_round:
        if m.is_watertight and m.euler_number == 2 and m.body_count == 1:
            rounded, rnd = round_around_y(v_reg, faces, views, force_round=force_round)
            if rnd["applied"]:
                result, final_masks = _try_displacement(v_reg, rounded - v_reg, v_reg, faces, views,
                                                       targets, base, 384, base)
                if result is v_reg:
                    rnd = {**rnd, "applied": False, "skipped_reason": "rounding failed outline or detail checks"}
                else:
                    rnd["vertices_rounded"] = int(np.count_nonzero(np.any(result != v_reg, axis=1)))
        else:
            rnd["skipped_reason"] = "rounding requires one closed boundary without a through-hole"
        bent, _ = bend_to_outlines(result, faces, views, n_iters=14, work_size=384,
                                  reference=v_reg, initial_masks=base)
        if not np.array_equal(bent, result):
            result = bent
            final_masks = render_masks(bent, faces, views)
    end = [iou_error(t, m) for t, m in zip(targets, final_masks)]
    fallback = reg.get("similarity_pose_before_axis_fit")
    if fallback is not None:
        unit, _, _ = normalized(m.vertices)
        uniform = (unit @ _make_rot(*fallback["angles"]).T) * fallback["scale"] + fallback["translation"]
        uniform_masks = render_masks(uniform, faces, views)
        if not _accept_masks(targets, uniform_masks, final_masks, registration=True):
            reg["discarded_provisional_fit"] = True
            v_reg = uniform
            base = uniform_masks
            start = [iou_error(t, r) for t, r in zip(targets, base)]
            yaw, pitch, roll = fallback["angles"]
            reg.update(yaw=round(yaw % 360, 2), pitch=round(pitch, 2), roll=round(roll, 2),
                       reg_loss_pct=round(float(np.mean(start) + .4 * max(start)), 2),
                       axis_scale_relative_to_y=[1., 1., 1.])
            fit_ok = max(start) <= 30.
            result, final_masks = v_reg, base
            rnd = {"applied": False, "skipped_reason": "axis-fit trial was worse in one or more views"}
            if fit_ok and max(start) > 2.5:
                result, _ = bend_to_outlines(v_reg, faces, views, n_iters=14, work_size=384)
                final_masks = render_masks(result, faces, views)
            end = [iou_error(t, r) for t, r in zip(targets, final_masks)]
    warnings = []
    if not fit_ok:
        warnings.append("Registered mesh exceeds 30% outline error in a reference view. Check the sheet and orientation.")
    elif max(end) > REVIEW_OUTLINE_ERROR:
        warnings.append("Mesh still exceeds 10% outline error in a reference view. Review the registered silhouettes.")
    supplied = sizes_in_metres(sizes_mm)
    if supplied is not None and np.any(np.abs(np.ptp(result, axis=0) / supplied - 1) > 0.10):
        warnings.append("One or more supplied dimensions differ by over 10% from the mesh after correction.")
    final_glb = None
    appearance = {"status": "preserved"}
    fv_info = {"ran": False, "projected": False}
    if fit_ok:
        out_dir.mkdir(parents=True, exist_ok=True)
        reg_glb = out_dir / "registered.glb"
        final_glb = out_dir / "corrected_geo.glb"
        if Path(glb_path).resolve() in (reg_glb.resolve(), final_glb.resolve(), (out_dir / "surfaced/model.glb").resolve()):
            raise ValueError("choose an output directory that leaves the source mesh intact")
        _export_source_parts(parts, v_reg[weld_map], reg_glb)
        _export_source_parts(parts, result[weld_map], final_glb)
        if project_colour and _has_transparency(parts):
            warnings.append("Colour projection skipped to preserve source transparency and materials.")
        elif project_colour:
            with tempfile.TemporaryDirectory(prefix=".project-", dir=out_dir) as directory:
                tmp = Path(directory)
                uv_mesh, surf = tmp / "unwrap.glb", tmp / "surfaced"
                if export_uv_glb(result, faces, uv_mesh):
                    rc, log = _run_tool([sys.executable, str(WORKBENCH / "fromviews.py"), str(uv_mesh),
                                        str(views_json), "--out", str(surf), "--size", str(tex_size)])
                    fv_info.update(ran=True, rc=rc)
                    detail = _parse_json(log)
                    if rc == 0 and detail.get("ok") is True and (surf / "model.glb").is_file():
                        destination = out_dir / "surfaced"
                        if destination.exists():
                            destination = Path(tempfile.mkdtemp(prefix="surfaced-", dir=out_dir))
                        if (surf / "report.json").is_file():
                            paths = (surf / "report.json").read_text()
                            old, new = (json.dumps(str(folder))[1:-1] for folder in (surf, destination))
                            (surf / "report.json").write_text(paths.replace(old, new))
                        surf.replace(destination)
                        final_glb = destination / "model.glb"
                        fv_info.update(projected=True, out=str(final_glb), unseen_share=detail.get("unseen_share"))
                        appearance = {"status": "replaced_with_projected_colour"}
                        warnings.append("The projected model replaces source colour, UVs and material properties. The geometry export retains them.")
                    else:
                        fv_info["error"] = detail.get("error") or log[-400:] or "colour projection produced no usable model"
                        warnings.append("Colour projection failed. The geometry export retains source materials.")
                else:
                    warnings.append("No UV atlas could be built with xatlas or Blender. The geometry export retains source materials.")
    out_dir.mkdir(parents=True, exist_ok=True)
    needs_review = max(end) > REVIEW_OUTLINE_ERROR or (project_colour and not fv_info["projected"])
    if supplied is not None:
        needs_review |= bool(np.any(np.abs(np.ptp(result, axis=0) / supplied - 1) > 0.10))
    report = {
        "ok": fit_ok,
        "accepted": fit_ok and not needs_review,
        "status": "rejected" if not fit_ok else ("review" if needs_review else "ready"),
        "final_glb": str(final_glb) if final_glb is not None else None,
        "registration": reg,
        "rounding": rnd,
        "bending": {
            "init_mean_iou_err_pct": round(float(np.mean(start)), 2),
            "init_worst_iou_err_pct": round(float(max(start)), 2),
            "final_mean_iou_err_pct": round(float(np.mean(end)), 2),
            "final_worst_iou_err_pct": round(float(max(end)), 2),
        },
        "views": [{"name": view["name"], "before_pct": round(a, 2), "after_pct": round(b, 2)}
                  for view, a, b in zip(views, start, end)],
        "appearance": appearance,
        "warnings": warnings,
        "fromviews": fv_info,
        "seconds": round(time.monotonic() - t0, 2),
    }
    (out_dir / "correction_report.json").write_text(json.dumps(report, indent=2))
    return report

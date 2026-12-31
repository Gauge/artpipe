"""Measure moving parts (axis, plane, angle, camera), complete repeating twins, and build hinged door leaves.

Piece 5 of the layer work (docs/dev/design/LAYERS.md, LAYERS-FORMAT.md).
Functions:
- `measure(picture, rows, tree, name) -> tree`: measure motion, place, axis, plane and camera (or add a question)
- `candidates(picture, rows, tree) -> questions`: propose moving-part candidates when the caller names none
- `repeat(picture, rows, tree, names) -> paint, made`: complete twins and mirror halves with place-bound lighting
- `leaf(picture, rows, tree, name, ...) -> dict`: whole hinged door leaf, edge strip, and back face
"""

from __future__ import annotations

import copy
import math
import re

import numpy as np

REF_SIDE = 1024.0         # longer canvas side (px) where pixel radii keep their tuned values
MIN_LEAF_SHARE = 0.08     # share of opening width (= 10 px on a 125 px opening): narrower asks instead of guessing
DEFAULT_FOCAL_RATIO = 1.2 # fallback focal_px / width when neither camera nor geometry sets it


# -- projective geometry helpers -----------------------------------------------------------------------------------

def _homography(src, dst):
    """Exact 3x3 projective homography mapping 4+ 2D points `src` to `dst`."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    rows = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, -u])
        rows.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, -v])
    _, _, vt = np.linalg.svd(np.asarray(rows, dtype=np.float64))
    h = vt[-1].reshape(3, 3)
    return h / (h[2, 2] if abs(h[2, 2]) > 1e-12 else 1.0)


def _apply_h(h, pts):
    pts = np.asarray(pts, dtype=np.float64)
    single = pts.ndim == 1
    p = pts[None, :] if single else pts
    q = np.column_stack([p, np.ones(len(p))]) @ h.T
    out = q[:, :2] / np.where(np.abs(q[:, 2:3]) > 1e-12, q[:, 2:3], 1e-12)
    return out[0] if single else out


def _img_center(tree, w=None, h=None):
    """Camera principal point: middle of `tree['picture']` if present, else middle of canvas."""
    pic = (tree or {}).get("picture")
    if pic is not None and len(pic) == 4:
        return (0.5 * (float(pic[0]) + float(pic[2])), 0.5 * (float(pic[1]) + float(pic[3])))
    W = float(w if w is not None else (tree or {}).get("width", 640))
    H = float(h if h is not None else (tree or {}).get("height", 480))
    return (0.5 * W, 0.5 * H)


def _plane_basis(quad, focal, s01, s12, center):
    """Recover 3D rectangle pose from 4 image corners [c0, c1, c2, c3] in order round the rectangle.

    Per LAYERS-FORMAT.md: `size = [s01, s12]` where `s01` is the true length of side c0->c1
    (the hinge edge for `hinge`) and `s12` is the true length of side c1->c2 (the leaf width).
    Maps local rectangle coords: c0=(0,0), c1=(0,s01), c2=(s12,s01), c3=(s12,0).
    Returns (B, ortho_err, aspect_ratio, scale) where B columns are (b_width, b_hinge, t0) in camera coords.
    """
    src = np.array([[0.0, 0.0], [0.0, s01], [s12, s01], [s12, 0.0]], dtype=np.float64)
    H = _homography(src, np.asarray(quad, dtype=np.float64) - np.asarray(center, dtype=np.float64))
    K_inv = np.diag([1.0 / focal, 1.0 / focal, 1.0])
    B = K_inv @ H
    nx, ny = np.linalg.norm(B[:, 0]), np.linalg.norm(B[:, 1])
    s = math.sqrt(max(1e-18, nx * ny))
    B = B / s
    if B[2, 2] < 0:
        B = -B
    nx, ny = np.linalg.norm(B[:, 0]), np.linalg.norm(B[:, 1])
    ortho = abs(float(B[:, 0] @ B[:, 1])) / max(1e-12, nx * ny)
    ratio = nx / max(1e-12, ny)
    return B, ortho, ratio, s


def _rect_pose_3d(quad, focal, size, img_center):
    """Orthonormal 3D frame (rx, ry, n_view, t0, s01, s12) for a planar quad [c0, c1, c2, c3].

    `size = [s01, s12]`: side c0->c1 has length `s01` along `ry` (hinge axis), side c1->c2 has length `s12` along `rx`.
    `n_view` points towards the camera so rotating `rx` toward `n_view` brings the free edge nearer first.
    """
    s01, s12 = float(size[0]), float(size[1])
    B, _, _, _ = _plane_basis(quad, focal, s01, s12, img_center)
    ry = B[:, 1] / max(1e-12, np.linalg.norm(B[:, 1]))
    rx = B[:, 0] - (B[:, 0] @ ry) * ry
    rx = rx / max(1e-12, np.linalg.norm(rx))
    t0 = B[:, 2]
    # Normal orthogonal to plane; positive hinge swings the free edge closer to the camera first
    n = np.cross(rx, ry)
    n = n / max(1e-12, np.linalg.norm(n))
    free_mid = t0 + 0.5 * s01 * ry + s12 * rx
    # Derivative of ||free_mid(theta)||^2 at theta=0 is 2 * s12 * (free_mid . n); nearer means negative derivative!
    if float(free_mid @ n) > 0:
        n = -n
    return rx, ry, n, t0, s01, s12


def _project_3d(pts_3d, focal, img_center):
    p = np.asarray(pts_3d, dtype=np.float64)
    z = np.where(np.abs(p[..., 2:3]) > 1e-6, p[..., 2:3], 1e-6)
    return p[..., :2] / z * focal + np.asarray(img_center, dtype=np.float64)


def _tree_rows(tree):
    """Return the part-row list of `tree` (`parts` per `layer_tree`, or `rows` if supplied)."""
    if tree is None:
        return []
    if "parts" in tree:
        return tree["parts"]
    if "rows" in tree:
        return tree["rows"]
    return tree.setdefault("parts", [])


def motion_matrix(tree, name, values=None):
    """3x3 projective motion matrix for `name` via piece 1's `layer_motion.matrix`."""
    import layer_motion

    names = {r.get("name") for r in _tree_rows(tree)}
    if name not in names:
        return np.eye(3, dtype=np.float64)
    return layer_motion.matrix(tree, name, values)


# -- input normalization -------------------------------------------------------------------------------------------

def _as_rgb(picture):
    arr = np.asarray(picture)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    return arr[..., :3].astype(np.uint8)


def _mask_map(rows, shape=None):
    """Normalize `rows` (list of element dicts, {name: mask}, or LayerSet) -> {name: bool (H, W)}."""
    out = {}
    if hasattr(rows, "layers"):
        for la in rows.layers:
            out[la.name] = np.asarray(la.alpha) > 127
        return out
    if isinstance(rows, dict):
        for k, v in rows.items():
            m = np.asarray(v)
            out[str(k)] = (m > 0.5) if m.dtype.kind == "f" else (m > 127 if m.max() > 1 else m > 0)
        return out
    for r in rows or ():
        if isinstance(r, dict) and r.get("name") and r.get("mask") is not None:
            m = np.asarray(r["mask"])
            out[r["name"]] = (m > 0.5) if m.dtype.kind == "f" else (m > 127 if m.max() > 1 else m > 0)
    return out


def _carrier_of(row):
    mw = row.get("moves_with")
    to = mw.get("to") if isinstance(mw, dict) else mw if isinstance(mw, str) else None
    return to or row.get("parent")


def _carrier_mask(tree, row, masks):
    """What a part is seen to hang on: its parent or, where that is a group without pixels, the parts resting beside it."""
    parent = _carrier_of(row)
    if parent is None or parent in masks:
        return masks.get(parent)
    beside = [masks[r["name"]] for r in _tree_rows(tree) if _carrier_of(r) == parent and r["name"] in masks
              and r["name"] != row["name"] and not r.get("motion")]
    return np.any(beside, axis=0) if beside else None


def _get_row(tree, name):
    rows = _tree_rows(tree)
    for r in rows:
        if r.get("name") == name:
            return r
    row = {"name": name}
    rows.append(row)
    return row


def _twin_stem(name):
    """Strip numeric or directional suffixes (`_1`, `_top_left`, `_tl`, etc.) to group twin siblings."""
    s = re.sub(r"(?:_(?:top|bottom|upper|lower|front|rear|back|left|right|north|south|east|west|tl|tr|bl|br|fl|fr|rl|rr))+$",
               "", str(name).lower())
    s = s.rstrip("0123456789_")
    return s


def _twin_names(tree, row, masks):
    """Return ordered list of twin names for `row` if explicitly listed or implied by siblings."""
    tw = row.get("twins")
    if isinstance(tw, dict) and tw.get("names"):
        names = [n for n in tw["names"] if n in masks]
        if len(names) >= 2:
            return names
    elif isinstance(tw, (list, tuple)) and len(tw) >= 2:
        names = [n for n in tw if n in masks]
        if len(names) >= 2:
            return names
    # Check children of `row` (e.g. measuring "hub" whose children are sail_1..sail_4 or sail_top_left..)
    all_rows = _tree_rows(tree)
    children = [r["name"] for r in all_rows
                if _carrier_of(r) == row["name"] and r["name"] in masks]
    if len(children) >= 3:
        # Keep only children with similar stem if mixed (e.g. rim + 8 paddles -> keep the 8 paddles)
        groups = {}
        for c in children:
            stem = _twin_stem(c)
            groups.setdefault(stem, []).append(c)
        best = max(groups.values(), key=len)
        if len(best) >= 3:
            return best
    # Check siblings sharing parent or `of` with same stem
    stem = _twin_stem(row["name"])
    parent, of = row.get("parent"), row.get("of")
    if stem and (parent or of):
        sibs = [r["name"] for r in all_rows
                if r["name"] in masks and _twin_stem(r["name"]) == stem
                and (r.get("parent") == parent if parent else r.get("of") == of)]
        if len(sibs) >= 2:
            return sibs
    return []


# -- geometry helpers: lines, quadrilaterals, ellipses, 3D plane fitting ------------------------------------------

def _principal_axis(mask):
    """(centroid_xy, unit_dir_xy, length, width) of a binary mask via PCA."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 4:
        return None
    pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
    mean = pts.mean(axis=0)
    centered = pts - mean
    cov = (centered.T @ centered) / max(1, len(pts))
    vals, vecs = np.linalg.eigh(cov)
    d = vecs[:, 1]
    proj_l = centered @ d
    proj_w = centered @ vecs[:, 0]
    return mean, d, float(proj_l.max() - proj_l.min()), float(proj_w.max() - proj_w.min())


def _intersect_lines_robust(lines):
    """Robust least-squares intersection of 2D lines `[(point, unit_dir), ...]`.

    Each line has normal n = (-dy, dx) and satisfies n . x = n . p. Uses IRLS Huber weights so an
    occluded twin whose principal axis is slightly shifted does not pull the center.
    """
    if len(lines) < 2:
        return None
    ns = np.array([[-d[1], d[0]] for _, d in lines], dtype=np.float64)
    bs = np.array([float(n @ p) for n, (p, _) in zip(ns, lines)], dtype=np.float64)
    w = np.ones(len(lines), dtype=np.float64)
    c = None
    for _ in range(6):
        A = ns * w[:, None]
        rhs = bs * w
        if np.linalg.cond(A.T @ A) > 1e8:
            return None
        c, *_ = np.linalg.lstsq(A, rhs, rcond=None)
        res = np.abs(ns @ c - bs)
        scale = max(1.5, float(np.median(res)) * 1.5)
        w = np.where(res <= scale, 1.0, scale / np.maximum(res, 1e-6))
    return c


def _line_from_pts(p0, p1):
    """Normalized line (a, b, c) with a*x + b*y + c = 0, a^2+b^2=1."""
    d = np.asarray(p1, dtype=np.float64) - np.asarray(p0, dtype=np.float64)
    n = np.array([-d[1], d[0]], dtype=np.float64)
    l = float(np.linalg.norm(n))
    if l < 1e-9:
        return None
    n /= l
    return np.array([n[0], n[1], -float(n @ p0)], dtype=np.float64)


def _fit_line_tls(pts):
    """Total least-squares line (a, b, c) through 2D points."""
    mean = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - mean, full_matrices=False)
    n = vt[-1]
    n = n / max(1e-12, np.linalg.norm(n))
    return np.array([n[0], n[1], -float(n @ mean)], dtype=np.float64)


def _intersect_two_lines(l1, l2):
    det = l1[0] * l2[1] - l1[1] * l2[0]
    if abs(det) < 1e-9:
        return None
    x = (l1[1] * l2[2] - l2[1] * l1[2]) / det
    y = (l2[0] * l1[2] - l1[0] * l2[2]) / det
    return np.array([x, y], dtype=np.float64)


def _clean_contour_lines(mask, occluder=None, max_lines=8):
    """Extract dominant straight boundary lines of `mask` (excluding boundaries touching `occluder`).

    Deterministic and robust to small protrusions (e.g. door handles) and occlusion notches:
    extracts clean contour runs, approximates them into straight segments, merges collinear segments
    (e.g. latch edge split by a doorknob), and refits each line by TLS on all clean inlier pixels.
    Returns list of dicts: `{"line": (a,b,c), "inliers": (K,2), "span": float, "p0": (2,), "p1": (2,)}`.
    """
    import cv2
    from scipy import ndimage

    m = mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return [], np.zeros((0, 2), dtype=np.float64), 0.0
    cnt = max(contours, key=cv2.contourArea)
    peri = float(cv2.arcLength(cnt, True))
    if cv2.contourArea(cnt) < 64 or peri < 20:
        return [], np.zeros((0, 2), dtype=np.float64), 0.0

    pts = cnt[:, 0, :].astype(np.float64)
    h, w = mask.shape
    if occluder is not None and occluder.any():
        occ_dil = ndimage.binary_dilation(occluder, iterations=4)
        xs = np.clip(pts[:, 0].astype(int), 0, w - 1)
        ys = np.clip(pts[:, 1].astype(int), 0, h - 1)
        clean = ~occ_dil[ys, xs]
    else:
        clean = np.ones(len(pts), bool)

    pts_clean = pts[clean] if clean.sum() >= 16 else pts
    if not clean.all() and clean.sum() >= 16:
        # Split contour into contiguous clean runs
        runs = []
        idx = np.flatnonzero(clean)
        breaks = np.flatnonzero(np.diff(idx) > 1) + 1
        for chunk in np.split(idx, breaks):
            if len(chunk) >= 6:
                runs.append(pts[chunk])
    else:
        runs = [pts]

    # Piecewise-linear segments from each clean run
    eps = max(1.5, 0.005 * peri)
    segs = []
    for run in runs:
        closed = len(runs) == 1 and clean.all()
        approx = cv2.approxPolyDP(run.astype(np.float32), eps, closed)[:, 0, :].astype(np.float64)
        n_seg = len(approx) if closed else len(approx) - 1
        for i in range(n_seg):
            p0, p1 = approx[i], approx[(i + 1) % len(approx)]
            length = float(np.linalg.norm(p1 - p0))
            if length >= max(8.0, 0.025 * peri):
                line = _line_from_pts(p0, p1)
                if line is not None:
                    segs.append((length, p0, p1, line))

    segs.sort(key=lambda t: t[0], reverse=True)
    # Cluster collinear segments (merges e.g. latch edge above and below a protruding doorknob!)
    tol = max(2.5, 0.006 * peri)
    clusters = []
    for length, p0, p1, line in segs:
        mid = 0.5 * (p0 + p1)
        ang = math.atan2(-line[0], line[1]) % math.pi
        merged = False
        for cl in clusters:
            da = abs(ang - cl["ang"])
            da = min(da, math.pi - da)
            dist = abs(float(cl["line"][0] * mid[0] + cl["line"][1] * mid[1] + cl["line"][2]))
            if da < math.radians(8.0) and dist <= tol * 1.6:
                cl["pts"].extend([p0, p1])
                cl["len"] += length
                merged = True
                break
        if not merged:
            clusters.append({"line": line, "ang": ang, "pts": [p0, p1], "len": length})

    # Refit each cluster line by TLS on all clean contour points within `tol`
    out = []
    for cl in clusters:
        l = cl["line"]
        d = np.abs(pts_clean[:, 0] * l[0] + pts_clean[:, 1] * l[1] + l[2])
        inliers = pts_clean[d <= tol]
        if len(inliers) < 8:
            continue
        l = _fit_line_tls(inliers)
        d = np.abs(pts_clean[:, 0] * l[0] + pts_clean[:, 1] * l[1] + l[2])
        inliers = pts_clean[d <= tol]
        if len(inliers) < 8:
            continue
        t_dir = np.array([-l[1], l[0]])
        proj = inliers @ t_dir
        span = float(proj.max() - proj.min())
        if span < max(10.0, 0.03 * peri):
            continue
        # Deduplicate nearly identical refitted lines
        ang = math.atan2(t_dir[1], t_dir[0]) % math.pi
        mid = inliers.mean(axis=0)
        dup = False
        for ex in out:
            da = abs(ang - ex["ang"])
            da = min(da, math.pi - da)
            ex_d = abs(float(ex["line"][0] * mid[0] + ex["line"][1] * mid[1] + ex["line"][2]))
            if da < math.radians(6.0) and ex_d <= tol * 1.5:
                dup = True
                break
        if not dup:
            p0 = inliers[int(np.argmin(proj))]
            p1 = inliers[int(np.argmax(proj))]
            out.append({"line": l, "inliers": inliers, "span": span, "count": len(inliers),
                        "ang": ang, "p0": p0, "p1": p1})

    out.sort(key=lambda r: r["count"] + 0.5 * r["span"], reverse=True)
    return out[:max_lines], pts_clean, peri


def _extract_quad(mask, occluder=None):
    """Extract the 4 true corners of a quadrilateral mask (robust to doorknobs and partial occlusion notches).

    Returns (4, 2) float64 corners in clockwise cyclic order, or None if not quadrilateral.
    """
    lines_info, pts_clean, peri = _clean_contour_lines(mask, occluder=occluder, max_lines=8)
    if len(lines_info) < 4:
        return None

    # Pick the best 4 lines that form a valid convex quadrilateral enclosing the clean contour
    # Prioritize lines with the highest contour support, ensuring 2 pairs of opposite sides (not 3 parallel)
    chosen = []
    for li in lines_info:
        # Don't take a 3rd line nearly parallel to 2 already chosen lines
        par_count = sum(1 for c in chosen if min(abs(li["ang"] - c["ang"]), math.pi - abs(li["ang"] - c["ang"])) < math.radians(18.0))
        if par_count >= 2:
            continue
        chosen.append(li)
        if len(chosen) == 4:
            break
    if len(chosen) < 4:
        return None

    # Order the 4 lines cyclically around the mask centroid using the angle from centroid to each line's midpoint
    centroid = pts_clean.mean(axis=0)
    def side_angle(li):
        mid = li["inliers"].mean(axis=0)
        return math.atan2(mid[1] - centroid[1], mid[0] - centroid[0])

    chosen.sort(key=side_angle)
    corners = []
    for k in range(4):
        pt = _intersect_two_lines(chosen[k]["line"], chosen[(k + 1) % 4]["line"])
        if pt is None or not np.all(np.isfinite(pt)):
            return None
        # Reject wild far-off intersections (near-parallel adjacent sides)
        if float(np.linalg.norm(pt - centroid)) > 2.0 * peri:
            return None
        corners.append(pt)
    corners = np.asarray(corners, dtype=np.float64)

    x, y = corners[:, 0], corners[:, 1]
    signed_area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    if signed_area < 0:
        corners = corners[::-1]
    return corners


def _opening_from_frame(frame_mask):
    """Extract the inner rectangular doorway/window opening enclosed by a U-shaped or O-shaped `frame_mask`.

    Returns None when `frame_mask` is L-shaped (e.g. one jamb occluded by an open door leaf),
    so we never invent a crooked diagonal triangle from a two-sided frame!
    """
    import cv2
    from scipy import ndimage

    if frame_mask is None or frame_mask.sum() < 100:
        return None
    contours, _ = cv2.findContours(frame_mask.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    pts = np.vstack(contours)
    hull = cv2.convexHull(pts)
    h, w = frame_mask.shape
    hull_m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(hull_m, [hull.astype(np.int32)], 1)
    cavity = (hull_m > 0) & ~frame_mask
    if cavity.sum() < 100:
        return None
    lbl, n = ndimage.label(cavity)
    if n == 0:
        return None
    sizes = np.bincount(lbl.ravel())[1:]
    best = int(np.argmax(sizes)) + 1
    cav = lbl == best
    # Verify the frame actually borders at least 3 sides of the cavity (left, right, top, or bottom)
    ys, xs = np.nonzero(cav)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    cw, ch = max(1, x1 - x0), max(1, y1 - y0)
    # Check frame presence immediately outside each of the 4 cavity sides (middle 60% of each side)
    pad = max(3, int(0.03 * max(cw, ch)))
    mx0, mx1 = x0 + int(0.2 * cw), x1 - int(0.2 * cw)
    my0, my1 = y0 + int(0.2 * ch), y1 - int(0.2 * ch)
    sides = 0
    if frame_mask[my0:my1 + 1, max(0, x0 - pad):x0 + 2].any():
        sides += 1
    if frame_mask[my0:my1 + 1, max(0, x1 - 1):min(w, x1 + pad + 1)].any():
        sides += 1
    if frame_mask[max(0, y0 - pad):y0 + 2, mx0:mx1 + 1].any():
        sides += 1
    if frame_mask[max(0, y1 - 1):min(h, y1 + pad + 1), mx0:mx1 + 1].any():
        sides += 1
    if sides < 3:
        return None
    return cav


def _extract_hinged_leaf_quad(op_quad, leaf_mask, occluder=None):
    """Extract ordered opening and leaf quads [hinge_0, hinge_1, latch_1, latch_0] even when one corner
    or edge of the leaf is occluded by foreground furniture (using the shared hinge edge!).

    Returns (op_ord, lf_ord, edge_err_px) or (None, None, inf).
    """
    lines_info, pts_clean, peri = _clean_contour_lines(leaf_mask, occluder=occluder, max_lines=8)
    if len(lines_info) < 3 or op_quad is None:
        return None, None, float("inf")

    # 1. Find which opening edge (i -> i+1) is collinear with a clean leaf boundary line!
    best_hinge = None
    for i in range(4):
        oa, ob = op_quad[i], op_quad[(i + 1) % 4]
        olen = float(np.linalg.norm(ob - oa))
        if olen < 10.0:
            continue
        oline = _line_from_pts(oa, ob)
        oang = math.atan2(ob[1] - oa[1], ob[0] - oa[0]) % math.pi
        odir = (ob - oa) / olen
        for li_idx, li in enumerate(lines_info):
            da = abs(li["ang"] - oang)
            da = min(da, math.pi - da)
            if da > math.radians(10.0):
                continue
            # Perpendicular distance of this leaf line's inliers to the opening edge line
            perp_d = float(np.median(np.abs(li["inliers"][:, 0] * oline[0] + li["inliers"][:, 1] * oline[1] + oline[2])))
            # Overlap along the opening edge segment [0, olen]
            t = (li["inliers"] - oa) @ odir
            overlap = float(max(0.0, min(olen, t.max()) - max(0.0, t.min()))) / olen
            if overlap < 0.25:
                continue
            score = perp_d + 15.0 * (1.0 - overlap) + 40.0 * da
            if best_hinge is None or score < best_hinge[0]:
                best_hinge = (score, perp_d, i, li_idx)

    if best_hinge is None or best_hinge[1] > max(8.0, 0.03 * peri):
        return None, None, float("inf")

    _, edge_err, op_i, h_li_idx = best_hinge
    op_ord = np.roll(op_quad, -op_i, axis=0)
    # Orient hinge top->bottom (or left->right if horizontal)
    d_h = op_ord[1] - op_ord[0]
    if (abs(d_h[1]) >= abs(d_h[0]) and op_ord[0, 1] > op_ord[1, 1]) or (abs(d_h[1]) < abs(d_h[0]) and op_ord[0, 0] > op_ord[1, 0]):
        op_ord = op_ord[[1, 0, 3, 2]]

    p0, p1 = op_ord[0].copy(), op_ord[1].copy()
    hinge_line = lines_info[h_li_idx]["line"]
    hinge_ang = lines_info[h_li_idx]["ang"]
    h_vec = p1 - p0
    h_len = max(1e-6, float(np.linalg.norm(h_vec)))
    h_unit = h_vec / h_len
    h_perp = np.array([-h_unit[1], h_unit[0]])

    # 2. Identify the latch line (nearly parallel to hinge line, farthest away from hinge line with strong span)
    rest = [li for idx, li in enumerate(lines_info) if idx != h_li_idx]
    latch_cands = []
    for li in rest:
        da = abs(li["ang"] - hinge_ang)
        da = min(da, math.pi - da)
        if da < math.radians(15.0):
            dist = abs(float(hinge_line[0] * li["inliers"][:, 0].mean()
                             + hinge_line[1] * li["inliers"][:, 1].mean() + hinge_line[2]))
            if dist >= 6.0:
                latch_cands.append((li["span"] * 0.5 + dist * 0.3, dist, li))
    if not latch_cands:
        return None, None, float("inf")
    latch_li = max(latch_cands, key=lambda t: t[0])[2]
    latch_line = latch_li["line"]

    # 3. Identify top edge (passes near p0) and bottom edge (passes near p1) from remaining non-hinge-parallel lines
    cross_cands = [li for li in rest if li is not latch_li and min(abs(li["ang"] - hinge_ang), math.pi - abs(li["ang"] - hinge_ang)) >= math.radians(15.0)]
    def pick_end_line(corner_pt):
        best = None
        for li in cross_cands:
            d = abs(float(li["line"][0] * corner_pt[0] + li["line"][1] * corner_pt[1] + li["line"][2]))
            if d <= max(14.0, 0.06 * h_len):
                # Must also intersect latch line cleanly
                inter = _intersect_two_lines(li["line"], latch_line)
                if inter is not None and float(np.linalg.norm(inter - corner_pt)) < 2.5 * h_len:
                    sc = d - 0.08 * li["span"]
                    if best is None or sc < best[0]:
                        best = (sc, li, inter)
        return best

    top_fit = pick_end_line(p0)
    bot_fit = pick_end_line(p1)

    # Also check vertical vanishing point from opening (hinge line intersected with opening's far edge)
    op_far_line = _line_from_pts(op_ord[3], op_ord[2])
    # Corners p3 (top-latch) and p2 (bottom-latch)
    if top_fit is not None:
        p3 = top_fit[2]
        # Refine p0 onto intersection of hinge line and top edge if very close to op_ord[0]
        p0_ref = _intersect_two_lines(hinge_line, top_fit[1]["line"])
        if p0_ref is not None and float(np.linalg.norm(p0_ref - p0)) < max(6.0, 0.03 * h_len):
            p0 = 0.5 * (p0 + p0_ref)
    else:
        # Top edge occluded: use topmost clean inlier along latch line!
        proj_l = (latch_li["inliers"] - p0) @ h_unit
        p3 = latch_li["inliers"][int(np.argmin(proj_l))]

    if bot_fit is not None and (top_fit is None or bot_fit[1] is not top_fit[1]):
        p2 = bot_fit[2]
        p1_ref = _intersect_two_lines(hinge_line, bot_fit[1]["line"])
        if p1_ref is not None and float(np.linalg.norm(p1_ref - p1)) < max(6.0, 0.03 * h_len):
            p1 = 0.5 * (p1 + p1_ref)
    else:
        # Bottom edge occluded (e.g. vase/furniture in front!): use lowest clean inlier along latch line!
        proj_l = (latch_li["inliers"] - p0) @ h_unit
        p2 = latch_li["inliers"][int(np.argmax(proj_l))]

    lf_ord = np.array([p0, p1, p2, p3], dtype=np.float64)
    return op_ord, lf_ord, edge_err


def _order_hinge_quads(op_quad, lf_quad):
    """Find the shared hinge edge between opening quad and leaf quad, and return both ordered as
    [hinge_top, hinge_bottom, latch_bottom, latch_top] so side 0->1 is the hinge edge.

    Returns (op_ordered, lf_ordered, edge_err_px) or (None, None, inf).
    """
    best = None
    for i in range(4):
        oa, ob = op_quad[i], op_quad[(i + 1) % 4]
        olen = float(np.linalg.norm(ob - oa))
        if olen < 6.0:
            continue
        for j in range(4):
            la, lb = lf_quad[j], lf_quad[(j + 1) % 4]
            # Check both orientations of the edge (same or reversed)
            for rev in (False, True):
                p0, p1 = (lb, la) if rev else (la, lb)
                # Distance between corresponding endpoints, plus perpendicular distance from leaf endpoints to opening edge
                ep_err = 0.5 * (float(np.linalg.norm(p0 - oa)) + float(np.linalg.norm(p1 - ob)))
                if best is None or ep_err < best[0]:
                    best = (ep_err, i, j, rev)
    if best is None:
        return None, None, float("inf")
    ep_err, i, j, rev = best

    # Roll opening so i -> i+1 is side 0->1
    op_ord = np.roll(op_quad, -i, axis=0)
    # Roll leaf so j -> j+1 (or reversed) is side 0->1
    if not rev:
        lf_ord = np.roll(lf_quad, -j, axis=0)
    else:
        # Reverse cyclic order so (j+1) -> j becomes 0 -> 1
        lf_rev = lf_quad[::-1]
        j_rev = (3 - ((j + 1) % 4)) % 4
        lf_ord = np.roll(lf_rev, -j_rev, axis=0)

    # Ensure hinge_top has smaller y (or smaller x if horizontal hinge like a trapdoor)
    d = op_ord[1] - op_ord[0]
    if abs(d[1]) >= abs(d[0]):
        flip = op_ord[0, 1] > op_ord[1, 1]
    else:
        flip = op_ord[0, 0] > op_ord[1, 0]
    if flip:
        op_ord = op_ord[[1, 0, 3, 2]]
        lf_ord = lf_ord[[1, 0, 3, 2]]
    return op_ord, lf_ord, ep_err


def _check_hinge_contradiction(op_ord, lf_ord, solved, row, out, masks):
    """Detect geometrically or physically contradictory hinged-door pictures (e.g. AI-generated impossible doors).

    Returns a short human-readable reason string if the picture contradicts itself, else None.
    """
    open_deg = float(solved.get("open_deg", 0.0))
    residual = float(solved.get("residual", 0.0))
    if abs(open_deg) > 115.0:
        return (f"solved angle {open_deg:.1f} deg exceeds physical opening limit (115 deg) "
                "and would flip the leaf across the doorway")
    if residual > 0.42:
        return f"perspective fit residual is too high ({residual:.2f}) for a rigid hinged rectangle"

    # Check hardware consistency: if a child handle/knob/latch sits right on the candidate hinge edge
    # while the free edge is taller (closer to camera) or ALSO carries hardware, the picture contradicts itself!
    name = row["name"]
    h_mid = 0.5 * (lf_ord[0] + lf_ord[1])
    l_mid = 0.5 * (lf_ord[2] + lf_ord[3])
    w_vec = l_mid - h_mid
    w_len = max(1.0, float(np.linalg.norm(w_vec)))
    w_unit = w_vec / w_len

    hw_near_hinge, hw_near_latch = [], []
    group = row.get("of")
    for cr in _tree_rows(out):
        cn = cr.get("name", "")
        if cn == name or cn not in masks:
            continue
        if _carrier_of(cr) != name and not (group and cr.get("of") == group):
            continue
        low = cn.lower()
        if not any(tok in low for tok in ("handle", "knob", "lever", "latch", "lock")):
            continue
        cm = masks[cn]
        if not cm.any():
            continue
        cy, cx = np.nonzero(cm)
        rel = float((np.array([cx.mean(), cy.mean()]) - h_mid) @ w_unit) / w_len
        if rel < 0.25:
            hw_near_hinge.append(cn)
        elif rel > 0.75:
            hw_near_latch.append(cn)

    if hw_near_hinge and hw_near_latch:
        return (f"hardware appears on both vertical edges ({', '.join(hw_near_hinge)} near candidate hinge "
                f"and {', '.join(hw_near_latch)} near latch)")
    if hw_near_hinge and not hw_near_latch:
        return f"handle/knob ({', '.join(hw_near_hinge)}) lies on the geometrically implied hinge edge"
    return None


def _solve_hinge(op_quad, lf_quad, width, height, known_focal=None, img_center=None, leaf_share=1.0):
    """Jointly solve (focal_px, aspect, open_deg, residual) from ordered opening and leaf quads.

    Both quads are ordered [hinge_0, hinge_1, latch_1, latch_0]. For a single door (`leaf_share=1.0`),
    both represent rectangles of size [aspect, 1.0]. For one leaf of a double door (`leaf_share=0.5`),
    the opening has width `1.0 / leaf_share = 2.0` while the leaf has width `1.0`.
    """
    from scipy.optimize import minimize

    center = img_center if img_center is not None else (width / 2.0, height / 2.0)
    op_w_unit = 1.0 / max(0.1, float(leaf_share))

    def eval_pair(f, asp):
        b1, o1, r1, s1 = _plane_basis(op_quad, f, asp, op_w_unit, center)
        b2, o2, r2, s2 = _plane_basis(lf_quad, f, asp, 1.0, center)
        # Hinge vectors must be parallel in 3D and the opening & leaf must share the same 3D hinge length
        ry1 = b1[:, 1] / max(1e-12, np.linalg.norm(b1[:, 1]))
        ry2 = b2[:, 1] / max(1e-12, np.linalg.norm(b2[:, 1]))
        hinge_par = 1.0 - abs(float(np.clip(ry1 @ ry2, -1.0, 1.0)))
        # Depth of hinge_0 must match between opening and leaf
        t_diff = float(np.linalg.norm(b1[:, 2] - b2[:, 2])) / max(1e-6, float(np.linalg.norm(b1[:, 2])))
        err = (o1 ** 2 + o2 ** 2 + math.log(max(1e-4, r1)) ** 2 + math.log(max(1e-4, r2)) ** 2
               + 2.0 * hinge_par + 0.5 * t_diff ** 2)
        return err, b1, b2

    # Coarse grid search over focal and aspect (avoids local minima)
    focals = [float(known_focal)] if known_focal else np.linspace(0.55, 2.2, 34) * width
    # Estimate rough aspect from opening image proportions to bracket search generously
    op_h = float(np.linalg.norm(op_quad[1] - op_quad[0]))
    op_w = max(1.0, float(np.linalg.norm(op_quad[3] - op_quad[0])) * float(leaf_share))
    rough_asp = float(np.clip(op_h / op_w, 0.3, 4.0))
    aspects = np.geomspace(max(0.25, rough_asp * 0.45), min(6.0, rough_asp * 2.5), 45)

    best = None
    for f in focals:
        for a in aspects:
            err, _, _ = eval_pair(float(f), float(a))
            if best is None or err < best[0]:
                best = (err, float(f), float(a))

    # Continuous Nelder-Mead refinement
    if known_focal:
        res = minimize(lambda x: eval_pair(float(known_focal), float(x[0]))[0],
                       [best[2]], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-7})
        f_opt, a_opt = float(known_focal), float(np.clip(res.x[0], 0.2, 8.0))
    else:
        res = minimize(lambda x: eval_pair(float(np.clip(x[0], 0.35 * width, 4.0 * width)),
                                           float(np.clip(x[1], 0.2, 8.0)))[0],
                       [best[1], best[2]], method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-7})
        f_opt = float(np.clip(res.x[0], 0.35 * width, 4.0 * width))
        a_opt = float(np.clip(res.x[1], 0.2, 8.0))

    err, _, _ = eval_pair(f_opt, a_opt)
    rx1, ry1, n1, t1, _, _ = _rect_pose_3d(op_quad, f_opt, (a_opt, op_w_unit), center)
    rx2, ry2, n2, t2, _, _ = _rect_pose_3d(lf_quad, f_opt, (a_opt, 1.0), center)
    # Signed opening angle: positive = leaf swung towards viewer (in direction of opening's camera-facing normal n1)
    open_deg = math.degrees(math.atan2(float(rx2 @ n1), float(rx2 @ rx1)))
    return {
        "focal_px": f_opt,
        "aspect": a_opt,
        "open_deg": open_deg,
        "residual": float(math.sqrt(max(0.0, err))),
    }


def _wheel_plane_from_params(center_xy, theta, alpha, radius_px, focal, img_center):
    """Build 3D wheel plane corners in image space from projected 3D center, tilt `theta`, tilt azimuth `alpha`,
    and apparent radius `radius_px` at `Z = 1`."""
    cx, cy = float(center_xy[0]), float(center_xy[1])
    ix, iy = float(img_center[0]), float(img_center[1])
    # 3D center at Z = 1
    C = np.array([(cx - ix) / focal, (cy - iy) / focal, 1.0], dtype=np.float64)
    # Normal in camera coords: tilted by `theta` from -Z (towards camera) along azimuth `alpha`
    n = np.array([math.sin(theta) * math.cos(alpha), math.sin(theta) * math.sin(alpha), -math.cos(theta)], dtype=np.float64)
    # Orthonormal basis (e1, e2) in the wheel plane, aligned with image axes when theta=0
    # e1 along major axis (perpendicular to tilt azimuth in XY, zero Z component!)
    e1 = np.array([-math.sin(alpha), math.cos(alpha), 0.0], dtype=np.float64)
    # e2 = n x e1 so (e1, e2) is right-handed with image y-down when theta=0 (wait: check orientation!)
    e2 = np.cross(e1, n)
    e2 /= max(1e-12, np.linalg.norm(e2))
    # Rotate (e1, e2) back by -alpha in the plane so at theta=0, e1=(1,0,0), e2=(0,1,0)
    ca, sa = math.cos(alpha), math.sin(alpha)
    u = -sa * e1 + ca * e2
    v = -ca * e1 - sa * e2
    # Ensure u points roughly +X and v points roughly +Y
    if u[0] < 0:
        u = -u
    if v[1] < 0:
        v = -v
    # Make sure (u, v) has positive 2D cross product (clockwise rotation in image coords)
    if u[0] * v[1] - u[1] * v[0] < 0:
        v = -v
    R = float(radius_px) / focal
    pts_3d = np.array([
        C + R * (-u - v),
        C + R * (u - v),
        C + R * (u + v),
        C + R * (-u + v),
    ], dtype=np.float64)
    return _project_3d(pts_3d, focal, img_center), n


def _fit_turn_twins(masks, twin_names, shape, hub_mask=None, rim_mask=None, known_focal=None):
    """Fit exact center, perspective plane (4 square corners), tilt, and step for N >= 3 repeating twins
    (e.g. windmill sails, waterwheel paddles). Uses radial line intersection + twin warp IoU optimization!"""
    import cv2
    from scipy.optimize import minimize

    h, w = shape
    img_center = (w / 2.0, h / 2.0)
    focal = float(known_focal) if known_focal else DEFAULT_FOCAL_RATIO * w
    N = len(twin_names)
    step_deg = 360.0 / N

    # 1. Fit radial axis line of each twin
    lines = []
    centroids = []
    twin_arrs = []
    for n in twin_names:
        m = masks[n]
        twin_arrs.append(m)
        info = _principal_axis(m)
        if info is not None:
            mean, d, length, width = info
            lines.append((mean, d))
            centroids.append(mean)

    # Center from robust intersection of twin radial axes (exact under perspective!)
    center = _intersect_lines_robust(lines) if len(lines) >= 2 else None
    if hub_mask is not None and hub_mask.any():
        hy, hx = np.nonzero(hub_mask)
        hc = np.array([float(hx.mean()), float(hy.mean())], dtype=np.float64)
        if center is None:
            center = hc
        else:
            # Blend or verify: radial intersection is exact for the plane, hub can be slightly forward along axle!
            hub_r = math.sqrt(float(hub_mask.sum()) / math.pi)
            if np.linalg.norm(center - hc) > 2.5 * max(hub_r, 10.0):
                center = hc
    if center is None:
        center = np.mean(centroids, axis=0) if centroids else np.array(img_center)

    # Sort twins clockwise around `center` so twin k maps to twin (k+1)%N under +step_deg!
    angles = [math.atan2(c[1] - center[1], c[0] - center[0]) for c in centroids]
    order = np.argsort(angles)
    twin_names = [twin_names[i] for i in order]
    twin_arrs = [twin_arrs[i] for i in order]

    # Estimate apparent radius from outer extent of twins (using 80th percentile of max radii to resist occlusion)
    max_rs = []
    for m in twin_arrs:
        ys, xs = np.nonzero(m)
        if len(xs):
            max_rs.append(float(np.hypot(xs - center[0], ys - center[1]).max()))
    radius_px = float(np.percentile(max_rs, 80)) if max_rs else 0.25 * min(w, h)

    # Downsample twin masks slightly for fast, smooth IoU optimization (target ~160 px wheel radius).
    # Fill interior openwork holes (e.g. lattice sails) during plane fitting ONLY so a sail with open
    # cells against sky matches its solid-filled twin over a building without over-tilting the plane!
    from scipy import ndimage as _ndi
    scale = min(1.0, 140.0 / max(radius_px, 1.0))
    sw, sh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
    fit_twins = []
    for m in twin_arrs:
        filled = _ndi.binary_fill_holes(_ndi.binary_closing(m, iterations=2))
        # Guard against convexly closing a huge U-shape: only use filled if it grew <= 2.4x
        use_m = filled if filled.sum() <= 2.4 * max(1, m.sum()) else m
        fit_twins.append(cv2.resize(use_m.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA))
    small_c = center * scale
    small_img_c = (sw / 2.0, sh / 2.0)
    small_f = focal * scale
    small_r = radius_px * scale

    # Also build soft blurred masks for smooth optimization landscape
    soft_twins = [cv2.GaussianBlur(m, (0, 0), 1.2) for m in fit_twins]
    src_sq = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]], dtype=np.float64)
    rad_step = math.radians(step_deg)
    R_step = np.array([[math.cos(rad_step), -math.sin(rad_step), 0.0],
                       [math.sin(rad_step), math.cos(rad_step), 0.0],
                       [0.0, 0.0, 1.0]], dtype=np.float64)

    # Optional rim ellipse hint to seed (theta, alpha)
    init_guesses = [(0.0, 0.0)]
    disc = None
    if rim_mask is not None and rim_mask.sum() > 80:
        rim_fit = _fit_ellipse_from_mask(rim_mask)
        if rim_fit is not None:
            th0 = math.acos(min(1.0, rim_fit["b"] / max(1e-6, rim_fit["a"])))
            al0 = math.radians(rim_fit["angle_deg"] + 90.0)
            init_guesses.extend([(th0, al0), (th0, al0 + math.pi)])
            if rim_fit["iou"] >= 0.8:
                disc = np.zeros((sh, sw), np.float32)
                cv2.ellipse(disc, ((rim_fit["cx"] * scale, rim_fit["cy"] * scale),
                                   (2 * rim_fit["a"] * scale, 2 * rim_fit["b"] * scale), rim_fit["angle_deg"]), 1.0, -1)

    # Coarse grid over (tilt theta in [0, 72 deg], azimuth alpha in [0, 2*pi))
    def score_plane(cx, cy, theta, alpha):
        theta = float(np.clip(theta, 0.0, math.radians(78.0)))
        plane, _ = _wheel_plane_from_params((cx, cy), theta, alpha, small_r, small_f, small_img_c)
        H = _homography(src_sq, plane)
        try:
            M = H @ R_step @ np.linalg.inv(H)
        except np.linalg.LinAlgError:
            return 1.0
        # Warp twin k forward by +step_deg onto twin (k+1)%N.
        # Use robust asymmetric overlap (recall of the smaller/visible twin + IoU median) so 1 occluded twin doesn't break the fit!
        pair_scores = []
        for k in range(N):
            warped = cv2.warpPerspective(soft_twins[k], M, (sw, sh), flags=cv2.INTER_LINEAR, borderValue=0.0)
            target = soft_twins[(k + 1) % N]
            inter = float(np.minimum(warped, target).sum())
            denom = min(float(warped.sum()), float(target.sum())) + 1e-6
            iou = inter / (float(warped.sum() + target.sum()) - inter + 1e-6)
            # Blend recall (occlusion-tolerant!) and IoU (prevents shrinking!)
            pair_scores.append(0.55 * (inter / denom) + 0.45 * iou)
        # Drop the worst pair if N >= 4 (handles up to 1 heavily occluded twin cleanly!)
        pair_scores.sort()
        kept = pair_scores[1:] if N >= 4 else pair_scores
        score = float(np.mean(kept))
        if disc is not None:  # a wheel that turns stays inside its own rim
            quarter = H @ np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]) @ np.linalg.inv(H)
            turned = cv2.warpPerspective(disc, quarter, (sw, sh), flags=cv2.INTER_LINEAR, borderValue=0.0)
            score = 0.5 * score + 0.5 * float(np.minimum(turned, disc).sum() / max(np.maximum(turned, disc).sum(), 1e-6))
        return 1.0 - score

    # Coarse search
    best = (score_plane(small_c[0], small_c[1], 0.0, 0.0), 0.0, 0.0)
    for th, al in init_guesses:
        v = score_plane(small_c[0], small_c[1], th, al)
        if v < best[0]:
            best = (v, th, al)
    for th_deg in (12, 24, 36, 48, 60):
        th = math.radians(th_deg)
        for al_deg in range(0, 360, 20):
            al = math.radians(al_deg)
            v = score_plane(small_c[0], small_c[1], th, al)
            if v < best[0]:
                best = (v, th, al)

    # Check both azimuth signs (perspective disambiguates alpha vs alpha + pi!)
    candidates_start = [
        (small_c[0], small_c[1], best[1], best[2]),
        (small_c[0], small_c[1], best[1], (best[2] + math.pi) % (2 * math.pi)),
    ]
    # Also include rim-seeded start if available
    if len(init_guesses) > 1:
        for th, al in init_guesses[1:]:
            candidates_start.append((small_c[0], small_c[1], th, al))

    best_opt = None
    for x0 in candidates_start:
        res = minimize(
            lambda x: score_plane(x[0], x[1], x[2], x[3]),
            list(x0),
            method="Nelder-Mead",
            options={"xatol": 1e-3, "fatol": 1e-4, "maxiter": 260},
        )
        if best_opt is None or res.fun < best_opt.fun:
            best_opt = res

    # If rim mask is present, also refine with rim ellipse consistency when tilt is close
    cx_f, cy_f = float(best_opt.x[0] / scale), float(best_opt.x[1] / scale)
    th_f = float(np.clip(best_opt.x[2], 0.0, math.radians(78.0)))
    al_f = float(best_opt.x[3] % (2.0 * math.pi))
    plane, normal = _wheel_plane_from_params((cx_f, cy_f), th_f, al_f, radius_px, focal, img_center)

    # Measure true pixel IoU & min-recall at full resolution for confidence (`sure`) and 3D-depth detection
    H_full = _homography(src_sq, plane)
    M_full = H_full @ R_step @ np.linalg.inv(H_full)
    overlaps, ious = [], []
    for k in range(N):
        w_m = cv2.warpPerspective(twin_arrs[k].astype(np.float32), M_full, (w, h), flags=cv2.INTER_LINEAR) > 0.5
        t_m = twin_arrs[(k + 1) % N]
        inter = float((w_m & t_m).sum())
        overlaps.append(inter / max(1.0, min(float(w_m.sum()), float(t_m.sum()))))
        ious.append(inter / max(1.0, float((w_m | t_m).sum())))
    sure = float(np.clip(np.median(overlaps), 0.0, 1.0))
    # Use 75th-percentile pairwise IoU so 1 heavily occluded flat twin (e.g. a windmill sail behind a tree)
    # does not trigger a false out-of-plane warning, whereas 3D out-of-plane paddles have low IoU everywhere!
    planar_iou = float(np.clip(np.percentile(ious, 75), 0.0, 1.0))

    # If twins protrude strongly out of the wheel plane (low planar IoU even on best pairs, e.g. 3D waterwheel paddles),
    # check if a multi-contour rim ellipse gives a cleaner tilt estimate and refine plane with it.
    out_of_plane = bool(N >= 4 and planar_iou < 0.65)
    if out_of_plane and rim_mask is not None and rim_mask.sum() > 80:
        rim_fit = _fit_ellipse_from_mask(rim_mask)
        if rim_fit is not None and rim_fit["iou"] >= 0.80:
            th_rim = math.acos(min(1.0, rim_fit["b"] / max(1e-6, rim_fit["a"])))
            # Blend tilt gently toward the flat rim's foreshortening when close in angle
            if abs(th_rim - th_f) <= math.radians(15.0):
                th_f = 0.5 * th_f + 0.5 * th_rim
                plane, normal = _wheel_plane_from_params((cx_f, cy_f), th_f, al_f, radius_px, focal, img_center)

    return {
        "center": [round(cx_f, 2), round(cy_f, 2)],
        "plane": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in plane],
        "size": [1.0, 1.0],
        "tilt_deg": round(math.degrees(th_f), 2),
        "azimuth_deg": round(math.degrees(al_f), 2),
        "normal_cam": [round(float(v), 5) for v in normal],
        "twins": twin_names,
        "step": round(step_deg, 3),
        "radius": round(radius_px, 2),
        "focal_px": round(focal, 2),
        "sure": round(sure, 3),
        "planar_iou": round(planar_iou, 3),
        "out_of_plane": out_of_plane,
    }


def _fit_ellipse_from_mask(mask):
    """Fit an ellipse to the outer boundary of a round mask (combining split pieces and convex hull to ignore occlusions)."""
    import cv2

    contours, _ = cv2.findContours(mask.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    areas = [cv2.contourArea(c) for c in contours]
    max_a = max(areas)
    if max_a < 16:
        return None
    # Keep all significant pieces so a rim split by a post, reed, or waterfall fits as one wheel!
    sig = [c for c, a in zip(contours, areas) if a >= 0.05 * max_a]
    all_pts = np.vstack(sig) if len(sig) > 1 else sig[0]
    hull = cv2.convexHull(all_pts)
    if len(hull) < 5:
        if len(all_pts) < 5:
            return None
        pts = all_pts
    else:
        # Keep contour points close to convex hull (outer rim pixels only, ignoring straight occlusion chords)
        raw = all_pts[:, 0, :]
        hull_poly = hull[:, 0, :].astype(np.float32)
        keep = [p for p in raw if abs(cv2.pointPolygonTest(hull_poly, (float(p[0]), float(p[1])), True)) <= 3.0]
        if len(keep) >= 12:
            pts = np.asarray(keep, dtype=np.float32).reshape(-1, 1, 2)
        else:
            pts = hull
    if len(pts) < 5:
        return None
    (cx, cy), (w_ax, h_ax), ang = cv2.fitEllipse(pts.astype(np.float32))
    if not all(math.isfinite(v) for v in (cx, cy, w_ax, h_ax, ang)) or max(w_ax, h_ax) < 8:
        return None
    if w_ax >= h_ax:
        a, b, major_deg = w_ax / 2.0, h_ax / 2.0, ang
    else:
        a, b, major_deg = h_ax / 2.0, w_ax / 2.0, (ang + 90.0) % 180.0
    # Measure how well the convex hull matches the fitted ellipse (IoU)
    h_img, w_img = mask.shape
    ell = np.zeros((h_img, w_img), np.uint8)
    cv2.ellipse(ell, (round(cx), round(cy)), (max(1, round(a)), max(1, round(b))), major_deg, 0, 360, 1, -1)
    hull_fill = np.zeros((h_img, w_img), np.uint8)
    cv2.fillPoly(hull_fill, [hull.astype(np.int32)], 1)
    inter = float(((ell > 0) & (hull_fill > 0)).sum())
    union = float(((ell > 0) | (hull_fill > 0)).sum())
    iou = inter / max(1.0, union)
    return {"cx": cx, "cy": cy, "a": a, "b": b, "angle_deg": major_deg, "iou": iou}


def _fit_turn_rim(mask, shape, known_focal=None, center_override=None):
    """Fit a `turn` center and perspective plane square from a circular/elliptical rim mask.

    Uses the exact 2D ellipse axes `(a, b, angle_deg)` so off-center wheels (e.g. wagon wheels near
    image corners) keep exact `2a x 2b` proportions with no center-offset tilt distortion!
    """
    h, w = shape
    ell = _fit_ellipse_from_mask(mask)
    if ell is None:
        return None
    focal = float(known_focal) if known_focal else DEFAULT_FOCAL_RATIO * w
    cx = float(center_override[0]) if center_override is not None else float(ell["cx"])
    cy = float(center_override[1]) if center_override is not None else float(ell["cy"])
    a, b = float(ell["a"]), float(ell["b"])
    theta = math.acos(min(1.0, b / max(1e-6, a)))
    alpha = math.radians(ell["angle_deg"] + 90.0)
    # Build exact tangent square aligned with the ellipse's major/minor axes in image space
    # (affine-exact for circles of any tilt anywhere in the frame, guaranteed convex & clockwise!).
    maj_rad = math.radians(ell["angle_deg"])
    u_maj = np.array([math.cos(maj_rad), math.sin(maj_rad)], dtype=np.float64) * a
    u_min = np.array([-math.sin(maj_rad), math.cos(maj_rad)], dtype=np.float64) * b
    c_pt = np.array([cx, cy], dtype=np.float64)
    # Ensure clockwise winding in image space (y-down: u x v > 0)
    if u_maj[0] * u_min[1] - u_maj[1] * u_min[0] < 0:
        u_min = -u_min
    plane = np.array([
        c_pt - u_maj - u_min,
        c_pt + u_maj - u_min,
        c_pt + u_maj + u_min,
        c_pt - u_maj + u_min,
    ], dtype=np.float64)
    normal = np.array([math.sin(theta) * math.cos(alpha), math.sin(theta) * math.sin(alpha), -math.cos(theta)], dtype=np.float64)
    return {
        "center": [round(cx, 2), round(cy, 2)],
        "plane": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in plane],
        "size": [1.0, 1.0],
        "tilt_deg": round(math.degrees(theta), 2),
        "azimuth_deg": round(math.degrees(alpha), 2),
        "normal_cam": [round(float(v), 5) for v in normal],
        "radius": round(a, 2),
        "focal_px": round(focal, 2),
        "sure": round(float(ell["iou"]), 3),
    }


# -- non-turn motion measurement: slide, swing, bend, flow ---------------------------------------------------------

def _contact_region(part_mask, parent_mask, radius=4):
    from scipy import ndimage

    if parent_mask is None or not parent_mask.any():
        return np.zeros_like(part_mask)
    eff_r = max(1, int(math.ceil(radius * max(part_mask.shape) / REF_SIDE)))
    return part_mask & ndimage.binary_dilation(parent_mask, iterations=eff_r)


def _measure_slide(part_mask, parent_mask):
    """Find sliding rail direction from contact edge with rails/frame, or long axis of rails.

    When `parent_mask` is a wide or L-shaped surface (e.g. an L-shaped road/path rather than a
    straight rail), measure the rail direction locally around `part_mask` so distant bends do not
    skew the slide vector.
    """
    from scipy import ndimage

    p_info = _principal_axis(part_mask)
    if p_info is None:
        return None
    p_mean, p_dir, p_len, p_wid = p_info
    info = _principal_axis(parent_mask) if (parent_mask is not None and parent_mask.any()) else None
    if info is not None:
        r_mean, r_dir, r_len, r_wid = info
        # If `parent_mask` is a wide/L-shaped path or surface (wider than the sliding part itself,
        # unlike a narrow rail or curtain rod), crop `parent_mask` to a local neighborhood around
        # `part_mask` to get the local track direction without distant bends skewing PCA!
        if (r_len < 2.6 * max(1.0, r_wid) or r_wid > 1.15 * max(1.0, min(p_len, p_wid))) and parent_mask.sum() > 2.5 * part_mask.sum():
            rad = max(12, int(round(0.9 * max(p_len, p_wid))))
            ys_p, xs_p = np.nonzero(part_mask)
            h, w = part_mask.shape
            y0, y1 = max(0, int(ys_p.min()) - rad), min(h, int(ys_p.max()) + rad + 1)
            x0, x1 = max(0, int(xs_p.min()) - rad), min(w, int(xs_p.max()) + rad + 1)
            local_par = np.zeros_like(parent_mask)
            local_par[y0:y1, x0:x1] = parent_mask[y0:y1, x0:x1]
            loc_info = _principal_axis(local_par)
            if loc_info is not None and loc_info[2] >= 1.35 * max(1.0, loc_info[3]):
                r_mean, r_dir, r_len, r_wid = loc_info
            else:
                r_dir = p_dir
        d = r_dir
        # Ensure consistent positive direction (+x or +y)
        if abs(d[0]) >= abs(d[1]) and d[0] < 0:
            d = -d
        elif abs(d[1]) > abs(d[0]) and d[1] < 0:
            d = -d
        # Travel range within rails
        ys_r, xs_r = np.nonzero(parent_mask)
        ys_p, xs_p = np.nonzero(part_mask)
        proj_r = np.column_stack([xs_r, ys_r]) @ d
        proj_p = np.column_stack([xs_p, ys_p]) @ d
        lo = float(proj_r.min() - proj_p.min())
        hi = float(proj_r.max() - proj_p.max())
        if lo > hi:
            lo, hi = -0.5 * p_len, 0.5 * p_len
        # Ensure slide range always includes 0 (rest) as required by `layer_tree.problems`
        lo = min(0.0, lo)
        hi = max(0.0, hi)
        sure = 0.85 if r_len > 1.25 * max(1.0, float(proj_p.max() - proj_p.min())) else 0.55
    else:
        d = p_dir
        lo, hi, sure = -0.5 * p_len, 0.5 * p_len, 0.45
    to = p_mean + d * 100.0
    return {
        "joint": {"x": round(float(p_mean[0]), 2), "y": round(float(p_mean[1]), 2),
                  "half": round(float(min(p_len, p_wid) / 2.0), 2), "by": "shape", "sure": round(sure, 3)},
        "motion": {"kind": "slide", "to": [round(float(to[0]), 2), round(float(to[1]), 2)],
                   "range": [round(lo, 1), round(hi, 1)]},
    }


def _robust_centerline(mask):
    """Fit a robust bone/limb centerline from mid-body cross-section midpoints (unbiased by slanted end cuts).

    Returns (line_abc, unit_dir, anchor_pt, length, body_width) or None.
    """
    info = _principal_axis(mask)
    if info is None:
        return None
    mean, approx_d, length, pca_w = info
    ys, xs = np.nonzero(mask)
    pts = np.column_stack([xs, ys]).astype(np.float64)
    proj = (pts - mean) @ approx_d
    lo, hi = float(np.percentile(proj, 20)), float(np.percentile(proj, 80))
    span = max(1.0, hi - lo)
    mids, widths = [], []
    perp = np.array([-approx_d[1], approx_d[0]], dtype=np.float64)
    for t in np.linspace(lo, hi, 12):
        band = np.abs(proj - t) <= max(1.5, 0.045 * span)
        if band.sum() >= 4:
            bp = pts[band]
            mids.append(bp.mean(axis=0))
            w_proj = (bp - mean) @ perp
            widths.append(float(np.percentile(w_proj, 98) - np.percentile(w_proj, 2)))
    if len(mids) >= 3:
        mids_arr = np.asarray(mids, dtype=np.float64)
        line = _fit_line_tls(mids_arr)
        d = np.array([-line[1], line[0]], dtype=np.float64)
        if float(d @ approx_d) < 0:
            d = -d
        anchor = mids_arr.mean(axis=0)
        # Ensure anchor lies strictly on `line`
        anchor = anchor - float(line[0] * anchor[0] + line[1] * anchor[1] + line[2]) * line[:2]
        body_w = float(np.median(widths)) if widths else pca_w
    else:
        line = _line_from_pts(mean, mean + approx_d)
        d, anchor, body_w = approx_d, mean, pca_w
    return line, d, anchor, length, max(2.0, body_w)


def _find_parent_pivot_lug(part_mask, parent_mask, seam_pt, seam_w, up_dir):
    """Detect a localized pin/lug/eyelet protruding from `parent_mask` right at the swing seam.

    When a hanging sign/lamp hangs from a small circular boss or ring sticking out of a larger beam/bracket,
    returns the centroid (x, y) and radius of that boss; returns None when the parent is a flat edge.
    """
    if parent_mask is None or not parent_mask.any():
        return None
    h, w = parent_mask.shape
    up = np.asarray(up_dir, dtype=np.float64)
    un = float(np.linalg.norm(up))
    if un < 1e-6:
        return None
    up = up / un
    perp = np.array([-up[1], up[0]], dtype=np.float64)

    py, px = np.nonzero(parent_mask)
    p_pts = np.column_stack([px, py]).astype(np.float64)
    rel = p_pts - seam_pt
    t_along = rel @ up
    t_perp = rel @ perp
    parent_total_w = float(np.percentile(t_perp, 98) - np.percentile(t_perp, 2))
    max_lug_w = max(24.0, min(0.35 * parent_total_w, 4.0 * max(seam_w, 6.0)))
    max_depth = int(round(max(36.0, 4.5 * max(seam_w, 8.0))))

    # Walk slice by slice from the seam into `parent_mask` along `up`, tracking the contiguous run near t_perp=0
    lug_pts = []
    lug_widths = []
    widened = False
    for step in range(1, max_depth + 1):
        sl = (t_along >= step - 0.7) & (t_along <= step + 0.7) & (np.abs(t_perp) <= max_lug_w * 1.6)
        if not sl.any():
            if len(lug_widths) >= 5:
                break
            continue
        sp = t_perp[sl]
        # Keep only the contiguous band touching near t_perp = 0
        near0 = np.abs(sp) <= max(seam_w * 1.5, 16.0)
        if not near0.any():
            break
        # Expand contiguously in sorted t_perp
        order = np.argsort(sp)
        sp_s = sp[order]
        seed_i = int(np.argmin(np.abs(sp_s)))
        lo_i = seed_i
        while lo_i > 0 and sp_s[lo_i] - sp_s[lo_i - 1] <= 2.5:
            lo_i -= 1
        hi_i = seed_i
        while hi_i < len(sp_s) - 1 and sp_s[hi_i + 1] - sp_s[hi_i] <= 2.5:
            hi_i += 1
        run_w = float(sp_s[hi_i] - sp_s[lo_i]) + 1.0
        # Also check full parent width at this slice (without the 1.6x window clip)
        full_sl = (t_along >= step - 0.7) & (t_along <= step + 0.7)
        full_w = float(np.ptp(t_perp[full_sl])) + 1.0 if full_sl.any() else run_w
        if lug_widths and full_w >= max(2.2 * max(lug_widths), max_lug_w * 1.4):
            widened = True
            break
        if run_w > max_lug_w:
            if lug_widths:
                widened = True
            break
        keep_idx = np.flatnonzero(sl)[order[lo_i:hi_i + 1]]
        lug_pts.append(p_pts[keep_idx])
        lug_widths.append(run_w)

    if widened and len(lug_widths) >= max(6, int(0.5 * seam_w)) and lug_pts:
        all_lug = np.vstack(lug_pts)
        center = all_lug.mean(axis=0)
        rad = max(3.0, 0.5 * float(np.median(lug_widths)))
        return center, rad
    return None


def _measure_swing(part_mask, parent_mask):
    """Find top pivot contact for a hanging/swinging part (including pin/lug bosses on the parent).

    When `parent_mask` surrounds the whole part (e.g. a clock pendulum inside a clock case),
    use the topmost narrow end of `part_mask` instead of the entire overlap centroid!
    """
    ys, xs = np.nonzero(part_mask)
    if len(xs) < 8:
        return None
    # Use a tight 2-px seam first so the pivot is not biased down into `part_mask`
    contact = _contact_region(part_mask, parent_mask, radius=2)
    if contact.sum() < 3:
        contact = _contact_region(part_mask, parent_mask, radius=5)
    # Trust `contact` as the pivot whenever it is localized (< 35% of the part), regardless of orientation
    if contact.sum() >= 3 and contact.sum() <= 0.35 * part_mask.sum():
        cy, cx = np.nonzero(contact)
        part_y0, part_y1 = int(ys.min()), int(ys.max())
        part_h = max(1.0, float(part_y1 - part_y0))
        # For a hanging part surrounded on the side/bottom by a stall/wall/frame, if contact touches
        # the top 25% of the part AND also wraps far below it, anchor at the topmost hanging edge!
        top_band = cy <= part_y0 + 0.25 * part_h
        if top_band.sum() >= 3 and float(cy.max() - cy.min()) > 0.35 * part_h:
            cx, cy = cx[top_band], cy[top_band]
        seam_pt = np.array([float(cx.mean()), float(cy.mean())], dtype=np.float64)
        seam_w = max(3.0, float(np.hypot(np.ptp(cx), np.ptp(cy))))
        # Direction from part centroid toward the seam (into parent)
        part_c = np.array([float(xs.mean()), float(ys.mean())], dtype=np.float64)
        up_dir = seam_pt - part_c
        lug = _find_parent_pivot_lug(part_mask, parent_mask, seam_pt, seam_w, up_dir)
        if lug is not None:
            l_pt, l_rad = lug
            return {
                "joint": {"x": round(float(l_pt[0]), 2), "y": round(float(l_pt[1]), 2),
                          "half": round(float(l_rad), 2), "by": "shape", "sure": 0.9},
                "motion": {"kind": "swing", "range": [-30.0, 30.0]},
            }
        # Only apply limb-chain refinement when NOT a hanging sign/lamp attached at its top to a huge frame
        at_top = seam_pt[1] <= part_y0 + 0.22 * part_h
        huge_parent = parent_mask is not None and parent_mask.sum() > 5.0 * part_mask.sum()
        if not (at_top and huge_parent):
            limb_res = _measure_limb_turn_joint(part_mask, parent_mask)
            if limb_res is not None:
                lpx, lpy, lhalf, lsure, lambig = limb_res
                p_info = _principal_axis(part_mask)
                if p_info is not None and p_info[2] >= 1.5 * max(1.0, p_info[3]):
                    res = {
                        "joint": {"x": round(lpx, 2), "y": round(lpy, 2),
                                  "half": round(lhalf, 2), "by": "shape", "sure": lsure},
                        "motion": {"kind": "swing", "range": [-30.0, 30.0]},
                    }
                    if lambig:
                        res["ambig"] = lambig
                    return res
        half = max(3.0, 0.5 * seam_w)
        return {
            "joint": {"x": round(float(seam_pt[0]), 2), "y": round(float(seam_pt[1]), 2),
                      "half": round(half, 2), "by": "shape", "sure": 0.85},
            "motion": {"kind": "swing", "range": [-30.0, 30.0]},
        }
    # Topmost strip of the hanging part
    y_min = int(ys.min())
    span = max(3, int(round(0.05 * max(1, int(ys.max()) - y_min))))
    top = ys <= y_min + span
    px, py = float(xs[top].mean()), float(y_min)
    half = max(3.0, 0.5 * float(np.ptp(xs[top])))
    return {
        "joint": {"x": round(px, 2), "y": round(py, 2), "half": round(half, 2), "by": "shape", "sure": 0.7},
        "motion": {"kind": "swing", "range": [-30.0, 30.0]},
    }


def _measure_limb_turn_joint(part_mask, parent_mask):
    """Estimate the anatomical/mechanical pivot where a non-circular turning part meets `parent_mask`.

    1. Bent limb-on-limb (elbow/knee/crane boom): intersect both robust centerlines.
    2. Limb entering a wider parent (shoulder/hip): project the 1-px seam onto the limb's robust centerline,
       placing the socket center between the deepest and median seam depth along the bone axis.
    Returns (px, py, half, sure, ambiguous_reason_or_None).
    """
    c_tight = _contact_region(part_mask, parent_mask, radius=1)
    if c_tight.sum() < 3:
        c_tight = _contact_region(part_mask, parent_mask, radius=3)
    if c_tight.sum() < 3:
        return None
    cy, cx = np.nonzero(c_tight)
    seam_pts = np.column_stack([cx, cy]).astype(np.float64)
    seam_c = seam_pts.mean(axis=0)
    seam_half = max(3.0, 0.5 * float(np.hypot(np.ptp(cx), np.ptp(cy))))

    p_cl = _robust_centerline(part_mask)
    if p_cl is None:
        return float(seam_c[0]), float(seam_c[1]), seam_half, 0.75, None
    l_part, d_part, anchor_p, len_p, w_p = p_cl
    # Orient `d_part` from seam toward the distal body of `part_mask`
    ys_p, xs_p = np.nonzero(part_mask)
    part_mean = np.array([float(xs_p.mean()), float(ys_p.mean())], dtype=np.float64)
    if float((part_mean - seam_c) @ d_part) < 0:
        d_part = -d_part

    # Case 1: bent limb-on-limb -> intersect robust centerlines!
    par_cl = _robust_centerline(parent_mask) if parent_mask is not None and parent_mask.any() else None
    if par_cl is not None:
        l_par, d_par, _, len_par, w_par = par_cl
        # Parent is also a limb/beam (elongated and comparable width, not a huge torso/wall)
        sin_ang = abs(float(d_part[0] * d_par[1] - d_part[1] * d_par[0]))
        if len_par >= 1.45 * w_par and w_par <= 2.2 * w_p and sin_ang >= 0.22:
            inter = _intersect_two_lines(l_part, l_par)
            if inter is not None and float(np.linalg.norm(inter - seam_c)) <= 1.25 * max(w_p, w_par):
                return float(inter[0]), float(inter[1]), round(0.5 * w_p, 2), 0.92, None

    # Case 2: limb entering a wider body/parent (or straight joint) -> project tight seam onto limb centerline!
    t_vals = (seam_pts - anchor_p) @ d_part
    t_min, t_med, t_max = float(t_vals.min()), float(np.median(t_vals)), float(t_vals.max())
    seam_depth = t_max - t_min
    if seam_depth >= 0.12 * w_p:
        # Curved/occluded socket seam (e.g. arm tucked into curved torso): socket sits between deepest & median seam
        t_piv = 0.5 * (t_min + t_med)
        sure = 0.85
        ambig = None
    else:
        # Completely flat perpendicular cut into a much wider body: exact inset depth cannot be known from silhouette alone
        t_piv = t_med - 0.25 * w_p
        sure = 0.65
        ambig = ("parent is much wider than part across a flat seam; confirm pivot depth inside parent"
                 if parent_mask.sum() >= 3.5 * part_mask.sum() else None)
    piv = anchor_p + t_piv * d_part
    return float(piv[0]), float(piv[1]), round(0.5 * w_p, 2), sure, ambig


def _measure_bend(part_mask, parent_mask, n_pts=7):
    """Trace centerline from root contact to tip for a bending part (branch, ribbon, pennant, skirt)."""
    from scipy import ndimage

    ys, xs = np.nonzero(part_mask)
    if len(xs) < 12:
        return None
    contact = _contact_region(part_mask, parent_mask, radius=5)
    if contact.sum() >= 3:
        cy, cx = np.nonzero(contact)
        root = np.array([float(cx.mean()), float(cy.mean())], dtype=np.float64)
        half = max(3.0, 0.5 * float(np.hypot(np.ptp(cx), np.ptp(cy))))
        sure = 0.8
    else:
        info = _principal_axis(part_mask)
        mean, d, _, wid = info
        pts = np.column_stack([xs, ys]).astype(np.float64)
        proj = (pts - mean) @ d
        # Pick the wider end as root (branches/tails taper towards the tip)
        lo_m = proj <= np.quantile(proj, 0.15)
        hi_m = proj >= np.quantile(proj, 0.85)
        perp = np.array([-d[1], d[0]])
        lo_w = float(np.ptp((pts[lo_m] - mean) @ perp)) if lo_m.any() else 0.0
        hi_w = float(np.ptp((pts[hi_m] - mean) @ perp)) if hi_m.any() else 0.0
        end = lo_m if lo_w >= hi_w else hi_m
        root = pts[end].mean(axis=0)
        half = max(3.0, 0.5 * max(lo_w, hi_w))
        sure = 0.6

    # Geodesic distance along mask from root via Dijkstra / Euclidean fallback
    dist = np.hypot(xs - root[0], ys - root[1])
    far = float(dist.max())
    if far < 4.0:
        return None
    line = []
    for k in range(n_pts):
        t = k / max(1, n_pts - 1)
        band = np.abs(dist / far - t) <= 0.08
        if not band.any():
            band = np.abs(dist / far - t) <= np.abs(dist / far - t).min() + 0.04
        line.append([round(float(xs[band].mean()), 2), round(float(ys[band].mean()), 2)])
    return {
        "joint": {"x": round(float(root[0]), 2), "y": round(float(root[1]), 2),
                  "half": round(half, 2), "by": "shape", "sure": round(sure, 3)},
        "motion": {"kind": "bend", "line": line, "range": [-25.0, 25.0]},
    }


def _measure_flow(rgb, part_mask):
    """Estimate streak direction inside `part_mask` via structure tensor (orthogonal to dominant gradient)."""
    import cv2

    ys, xs = np.nonzero(part_mask)
    if len(xs) < 20:
        return None
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3)
    jxx = float((gx[part_mask] ** 2).mean())
    jyy = float((gy[part_mask] ** 2).mean())
    jxy = float((gx[part_mask] * gy[part_mask]).mean())
    # Minor eigenvector of gradient tensor = direction along streaks!
    vals, vecs = np.linalg.eigh(np.array([[jxx, jxy], [jxy, jyy]], dtype=np.float64))
    d = vecs[:, 0]
    coherence = (vals[1] - vals[0]) / max(1e-9, vals[1] + vals[0])
    if coherence < 0.08:
        # Fall back to long axis of mask
        info = _principal_axis(part_mask)
        d = info[1] if info is not None else np.array([1.0, 0.0])
    c = np.array([float(xs.mean()), float(ys.mean())], dtype=np.float64)
    pts = np.column_stack([xs, ys]).astype(np.float64)
    proj = (pts - c) @ d
    p0 = c + float(np.quantile(proj, 0.1)) * d
    p1 = c + float(np.quantile(proj, 0.9)) * d
    return {
        "motion": {"kind": "flow", "line": [[round(float(p0[0]), 2), round(float(p0[1]), 2)],
                                            [round(float(p1[0]), 2), round(float(p1[1]), 2)]],
                   "range": [0.0, 40.0]},
        "sure": round(float(np.clip(0.4 + 0.6 * coherence, 0.0, 1.0)), 3),
    }


# -- public API ----------------------------------------------------------------------------------------------------

def _plane_normal_3d(plane, size, focal, center):
    """Unit 3D normal in camera frame for a 4-corner perspective rectangle `plane` with aspect `size`."""
    import cv2

    if not isinstance(plane, (list, tuple)) or len(plane) != 4:
        return None
    if not isinstance(size, (list, tuple)) or len(size) != 2:
        return None
    sw, sh = float(size[0]), float(size[1])
    if sw <= 0 or sh <= 0:
        return None
    local = np.array([[-sw / 2, -sh / 2], [sw / 2, -sh / 2], [sw / 2, sh / 2], [-sw / 2, sh / 2]], dtype=np.float64)
    H, _ = cv2.findHomography(local, np.asarray(plane, dtype=np.float64))
    if H is None:
        return None
    K = np.array([[focal, 0.0, center[0]], [0.0, focal, center[1]], [0.0, 0.0, 1.0]], dtype=np.float64)
    KiH = np.linalg.inv(K) @ H
    n1, n2 = float(np.linalg.norm(KiH[:, 0])), float(np.linalg.norm(KiH[:, 1]))
    if n1 <= 1e-9 or n2 <= 1e-9:
        return None
    n = np.cross(KiH[:, 0] / n1, KiH[:, 1] / n2)
    nn = float(np.linalg.norm(n))
    return (n / nn) if nn > 1e-9 else None


def _descendant_rows(tree, root_name):
    """Return all rows in `tree` whose ancestor chain reaches `root_name`."""
    rows = _tree_rows(tree)
    by_parent = {}
    for r in rows:
        p = r.get("parent")
        if p:
            by_parent.setdefault(p, []).append(r)
    out, stack, seen = [], list(by_parent.get(root_name, ())), {root_name}
    while stack:
        cur = stack.pop(0)
        nm = cur.get("name")
        if not nm or nm in seen:
            continue
        seen.add(nm)
        out.append(cur)
        stack.extend(by_parent.get(nm, ()))
    return out


def _needs_multi_view(tree, row, kind, focal, center, *, twin_names=()):
    """Return carried parts whose declared motions or measured planes need another view."""
    name = row["name"]
    mot = row.get("motion") or {}
    desc = _descendant_rows(tree, name)
    if not desc:
        return []

    # 1. Explicit plane on `row` vs explicit plane on a carried descendant pointing > 25 deg apart
    n_self = _plane_normal_3d(mot.get("plane"), mot.get("size"), focal, center) if mot.get("plane") is not None else None
    if n_self is not None:
        conflict = []
        for d in desc:
            dm = d.get("motion") or {}
            n_d = _plane_normal_3d(dm.get("plane"), dm.get("size"), focal, center) if dm.get("plane") is not None else None
            if n_d is not None:
                ang = math.degrees(math.acos(min(1.0, abs(float(np.dot(n_self, n_d))))))
                if ang > 25.0:
                    conflict.append(d["name"])
        if conflict:
            return conflict

    # A turning carrier with no measured shared plane cannot resolve a carried perspective joint.
    known_twins = set((row.get("twins") or {}).get("names") or ()) | set(twin_names or ())
    if kind == "turn" and not known_twins and n_self is None:
        return [d["name"] for d in desc if (d.get("motion") or {}).get("kind") == "hinge"
                or (d.get("motion") or {}).get("plane") is not None or d.get("twins")]
    return []


def measure(picture, rows, tree, name):
    """Measure motion, place, axis, plane and camera for `name` (or add a question to `tree["questions"]`).

    Returns an updated copy of `tree` (`artpipe.parttree/1`).
    """
    rgb = _as_rgb(picture)
    h, w = rgb.shape[:2]
    masks = _mask_map(rows, (h, w))
    out = copy.deepcopy(tree) if tree else {"schema": "artpipe.parttree/1", "parts": []}
    out.setdefault("width", w)
    out.setdefault("height", h)
    if "parts" not in out and "rows" not in out:
        out["parts"] = []
    out.setdefault("questions", [])
    row = _get_row(out, name)
    cam = out.get("camera") or {}
    known_focal = cam.get("focal_px") if cam.get("by") in ("caller", "hinge", "truth") else None

    mot = row.get("motion") or {}
    kind = mot.get("kind")

    # Infer kind if not given
    twins = _twin_names(out, row, masks)
    if name not in masks:  # a group has no pixels of its own: it is as large as what it carries
        up = {r["name"]: r.get("parent") for r in _tree_rows(out)}
        inside = set()
        for part in masks:
            at, seen = up.get(part), set()
            while at is not None and at != name and at not in seen:
                seen.add(at)
                at = up.get(at)
            if at == name:
                inside.add(part)
        if inside:
            masks[name] = np.any([masks[part] for part in inside], axis=0)
    if not kind:
        if len(twins) >= 3:
            kind = "turn"
        elif row.get("opening") and row["opening"] in masks:
            kind = "hinge"
        elif name in masks:
            # Check if round rim
            ell = _fit_ellipse_from_mask(masks[name])
            if ell is not None and ell["iou"] >= 0.82:
                kind = "turn"
            else:
                kind = "swing"

    # Refuse to fake single-view rotation on a cap/head/turret carrying parts facing another way;
    # record it in `row["open"]` and leave `row` resting.
    f_chk = float(known_focal) if known_focal else DEFAULT_FOCAL_RATIO * w
    multi_conflict = _needs_multi_view(out, row, kind, f_chk, _img_center(out, w, h), twin_names=twins if len(twins) >= 3 else ())
    if multi_conflict:
        pm = masks.get(name)
        if pm is not None and pm.any():
            ys_m, xs_m = np.nonzero(pm)
            box = [int(xs_m.min()), int(ys_m.min()), int(xs_m.max()) + 1, int(ys_m.max()) + 1]
        else:
            box = [0, 0, w, h]
        row.pop("motion", None)
        row.setdefault("open", []).append({
            "check": "axis",
            "at": box,
            "say": f"{name} carries parts ({', '.join(multi_conflict[:4])}) facing another way and needs more than one view; not faked",
            "tried": 1,
        })
        return out

    # 1. HINGE (door leaf + opening)
    if kind == "hinge":
        leaf_mask = masks.get(name)
        op_name = row.get("opening") or mot.get("opening")
        if not op_name:
            # Look for a sibling/parent row marked as opening or matching `<stem>_opening`
            for cand in (f"{name}_opening", name.replace("_leaf", "_opening"), "door_opening", "opening"):
                if cand in masks and cand != name:
                    op_name = cand
                    break
        op_mask = masks.get(op_name) if op_name else None
        if op_mask is None and leaf_mask is not None and leaf_mask.any():
            # Fallback 1: extract inner opening cavity from a doorframe (`door_frame`, `frame`, or parent)
            # ONLY accept a cavity that actually overlaps `leaf_mask` and is of comparable size (not a whole building!).
            leaf_a = int(leaf_mask.sum())
            for fcand in (row.get("parent"), f"{name}_frame", name.replace("_leaf", "_frame"), "door_frame", "frame"):
                if fcand and fcand in masks and fcand != name:
                    cav = _opening_from_frame(masks[fcand])
                    if (cav is not None and cav.sum() >= 100
                            and (cav & leaf_mask).sum() >= 0.4 * leaf_a
                            and cav.sum() <= 6.5 * leaf_a):
                        op_mask = cav
                        break
        if op_mask is None and leaf_mask is not None and leaf_mask.any():
            # Fallback 2: infer opening cavity from `room | leaf_mask` when caller didn't pass an explicit opening mask
            for rcand in ("room", "interior", "inside", "doorway"):
                if rcand in masks and masks[rcand].any():
                    op_mask = masks[rcand] | leaf_mask
                    break
        if leaf_mask is None or not leaf_mask.any():
            out["questions"].append({"about": name, "ask": f"{name} has no visible mask to measure its hinge",
                                     "choices": ["supply mask", "set plane"], "at": [0, 0, w, h]})
            return out

        # Build foreground occluder mask ONLY from layers known to lie in front of `name`
        # (never include background/walls/floor behind the door, or children like door_knob!).
        occ = np.zeros((h, w), bool)
        parts_map = {r["name"]: r for r in _tree_rows(out)}
        in_front = {o["front"] for o in out.get("orders", []) if o.get("behind") == name}
        leaf_area = int(leaf_mask.sum())
        ignore = {name, op_name, row.get("parent"), "wall", "walls", "floor", "room", "frame", "door_frame", "background"}
        for oname, omask in masks.items():
            if oname in ignore:
                continue
            orow = parts_map.get(oname, {})
            if orow.get("parent") == name or orow.get("role") in ("scene", "background", "shadow"):
                continue
            if in_front:
                if oname in in_front:
                    occ |= omask
            else:
                # Without explicit orders, only treat compact foreground objects (not whole walls/rooms)
                # that actually share a boundary with `leaf_mask` as candidate occluders
                if 32 <= int(omask.sum()) <= 3 * max(leaf_area, 500):
                    occ |= omask

        op_quad = _extract_quad(op_mask) if op_mask is not None and op_mask.any() else None

        # Check leaf width: < 10 px asks instead!
        ys, xs = np.nonzero(leaf_mask)
        box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]

        # Closed door (no separate opening cavity, or opening matches leaf >= 85%):
        # use the leaf's own 4 corners and infer hinge side from child handle/knob or hinges!
        closed_door = False
        if op_mask is None or not op_mask.any():
            closed_door = True
        elif op_mask is not None and leaf_mask is not None:
            inter_ol = float((op_mask & leaf_mask).sum())
            union_ol = float((op_mask | leaf_mask).sum())
            if inter_ol / max(1.0, union_ol) >= 0.85:
                closed_door = True

        if closed_door and (op_quad is None or op_mask is None or (op_mask & leaf_mask).sum() / max(1.0, (op_mask | leaf_mask).sum()) >= 0.85):
            lf_quad = _extract_quad(leaf_mask, occluder=occ if occ.any() else None)
            if lf_quad is None:
                # Fallback to minAreaRect when a small closed door has slightly wavy ink edges
                import cv2
                cnts, _ = cv2.findContours(leaf_mask.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts:
                    rect = cv2.minAreaRect(max(cnts, key=cv2.contourArea))
                    lf_quad = cv2.boxPoints(rect).astype(np.float64)
            if lf_quad is None:
                out["questions"].append({
                    "about": name,
                    "ask": f"could not find four corners for closed door {name}; give the hinge edge and corners",
                    "choices": ["set plane", "skip motion"],
                    "at": box,
                })
                return out
            # Sort corners into [top_left, bot_left, bot_right, top_right]
            cy_q, cx_q = lf_quad[:, 1].mean(), lf_quad[:, 0].mean()
            left_pts = sorted([p for p in lf_quad if p[0] <= cx_q], key=lambda p: p[1])
            right_pts = sorted([p for p in lf_quad if p[0] > cx_q], key=lambda p: p[1])
            if len(left_pts) != 2 or len(right_pts) != 2:
                by_x = sorted(lf_quad, key=lambda p: p[0])
                left_pts = sorted(by_x[:2], key=lambda p: p[1])
                right_pts = sorted(by_x[2:], key=lambda p: p[1])
            tl, bl = np.asarray(left_pts[0], float), np.asarray(left_pts[1], float)
            tr, br = np.asarray(right_pts[0], float), np.asarray(right_pts[1], float)

            # Infer the hinge side from associated hardware only.
            sides = set()
            hinge_side = mot.get("hinge_side")
            if hinge_side not in ("left", "right"):
                x_lo, x_hi = float(xs.min()), float(xs.max())
                w_span = max(1.0, x_hi - x_lo)
                for cr in _tree_rows(out):
                    cname = cr.get("name", "")
                    if cname == name or cname not in masks:
                        continue
                    group = row.get("of")
                    is_child = cr.get("parent") == name or (group and cr.get("of") == group)
                    if not is_child:
                        continue
                    cm = masks[cname]
                    if not cm.any():
                        continue
                    _, cxs = np.nonzero(cm)
                    rel_x = (float(cxs.mean()) - x_lo) / w_span
                    low = cname.lower()
                    if any(tok in low for tok in ("handle", "knob", "lever", "latch", "lock")):
                        if rel_x >= 0.58:
                            sides.add("left")
                        elif rel_x <= 0.42:
                            sides.add("right")
                    elif "hinge" in low:
                        if rel_x <= 0.42:
                            sides.add("left")
                        elif rel_x >= 0.58:
                            sides.add("right")
                if len(sides) == 1:
                    hinge_side = next(iter(sides))

            if hinge_side not in ("left", "right"):
                reason = "hardware points to opposite edges" if sides else "there is no clear handle or hinge"
                out["questions"].append({
                    "about": name,
                    "ask": f"{name}: {reason}. Which edge is the hinge?",
                    "choices": ["left", "right", "set plane", "skip motion"],
                    "at": box,
                })
                return out

            lf_ord = np.array([tl, bl, br, tr] if hinge_side == "left" else [tr, br, bl, tl], dtype=np.float64)
            # Guard against occluded/grass-notched bottom or top corners on small closed doors:
            # if the top and bottom edges diverge by > 10 deg, regularize into a clean parallelogram
            # using the cleaner edge slope so projective 3D hinge pose does not blow up!
            top_v = lf_ord[3] - lf_ord[0]
            bot_v = lf_ord[2] - lf_ord[1]
            t_ang = math.atan2(top_v[1], top_v[0])
            b_ang = math.atan2(bot_v[1], bot_v[0])
            ang_diff = abs((t_ang - b_ang + math.pi) % (2 * math.pi) - math.pi)
            if ang_diff > math.radians(10.0):
                # Prefer the edge closer to horizontal (top lintel is rarely occluded by grass/floor!)
                h_l = float(np.linalg.norm(lf_ord[1] - lf_ord[0]))
                h_r = float(np.linalg.norm(lf_ord[2] - lf_ord[3]))
                h_use = max(h_l, h_r)
                h_dir = (lf_ord[1] - lf_ord[0]) / max(1e-6, h_l)
                if abs(math.sin(t_ang)) <= abs(math.sin(b_ang)):
                    lf_ord[1] = lf_ord[0] + h_use * h_dir
                    lf_ord[2] = lf_ord[3] + h_use * h_dir
                else:
                    lf_ord[0] = lf_ord[1] - h_use * h_dir
                    lf_ord[3] = lf_ord[2] - h_use * h_dir
            h_len = max(1.0, float(np.linalg.norm(lf_ord[1] - lf_ord[0])))
            w_len = max(1.0, float(np.linalg.norm(lf_ord[3] - lf_ord[0])))
            asp = round(h_len / w_len, 4)
            if not cam.get("focal_px"):
                out["camera"] = {"focal_px": round(DEFAULT_FOCAL_RATIO * w, 2), "by": "shape"}
            hx, hy = 0.5 * (lf_ord[0] + lf_ord[1])
            row["joint"] = {"x": round(float(hx), 2), "y": round(float(hy), 2),
                            "half": round(float(h_len / 2.0), 2), "by": "shape", "sure": 0.85}
            row["motion"] = {
                **mot,
                "kind": "hinge",
                "plane": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in lf_ord],
                "size": [asp, 1.0],
                "open_deg": 0.0,
                "opening_plane": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in lf_ord],
                "range": mot.get("range") or [-55.0, 55.0],
            }
            return out

        if op_quad is None:
            out["questions"].append({
                "about": name,
                "ask": f"could not find four corners for {name}'s opening; give the hinge edge and corners",
                "choices": ["set plane", "skip motion"],
                "at": box,
            })
            return out

        op_ord, lf_ord, edge_err = _extract_hinged_leaf_quad(op_quad, leaf_mask, occluder=occ if occ.any() else None)
        if (op_ord is None or lf_ord is None) and occ.any():
            op_ord, lf_ord, edge_err = _extract_hinged_leaf_quad(op_quad, leaf_mask, occluder=None)
        if op_ord is None or lf_ord is None:
            lf_quad = _extract_quad(leaf_mask, occluder=occ)
            if lf_quad is not None:
                op_ord, lf_ord, edge_err = _order_hinge_quads(op_quad, lf_quad)
        if op_ord is None or lf_ord is None:
            out["questions"].append({
                "about": name,
                "ask": f"could not find four corners for {name} sharing a hinge edge with its opening; give the hinge edge and corners",
                "choices": ["set plane", "skip motion"],
                "at": box,
            })
            return out
        # Measure leaf width perpendicular to the hinge edge
        h_vec = lf_ord[1] - lf_ord[0]
        h_len = max(1e-6, float(np.linalg.norm(h_vec)))
        h_perp = np.array([-h_vec[1], h_vec[0]]) / h_len
        leaf_w_px = max(abs(float((lf_ord[2] - lf_ord[0]) @ h_perp)), abs(float((lf_ord[3] - lf_ord[0]) @ h_perp)))
        op_w_px = max(abs(float((op_ord[2] - op_ord[0]) @ h_perp)), abs(float((op_ord[3] - op_ord[0]) @ h_perp)))
        min_leaf_w = max(2.0, MIN_LEAF_SHARE * op_w_px)
        if leaf_w_px < min_leaf_w:
            out["questions"].append({
                "about": name,
                "ask": f"{name} shows only {leaf_w_px:.1f} px of width (under {min_leaf_w:.1f} px); confirm its opening angle",
                "choices": ["set angle", "set plane", "skip motion"],
                "at": box,
            })
            return out

        leaf_share = float(mot.get("leaf_share") or 1.0)
        solved = _solve_hinge(op_ord, lf_ord, w, h, known_focal=known_focal, img_center=_img_center(out, w, h), leaf_share=leaf_share)
        contradiction = _check_hinge_contradiction(op_ord, lf_ord, solved, row, out, masks)
        if contradiction:
            # Also try the opposite jamb of the opening in case the first matched edge was a spurious overlap
            op_alt = op_ord[[3, 2, 1, 0]]
            lf_alt = lf_ord[[3, 2, 1, 0]]
            h_alt_err = 0.5 * (float(np.linalg.norm(lf_alt[0] - op_alt[0])) + float(np.linalg.norm(lf_alt[1] - op_alt[1])))
            alt_ok = False
            if h_alt_err < 0.25 * max(20.0, h_len):
                solved_alt = _solve_hinge(op_alt, lf_alt, w, h, known_focal=known_focal,
                                          img_center=_img_center(out, w, h), leaf_share=leaf_share)
                if _check_hinge_contradiction(op_alt, lf_alt, solved_alt, row, out, masks) is None:
                    op_ord, lf_ord, solved = op_alt, lf_alt, solved_alt
                    h_vec = lf_ord[1] - lf_ord[0]
                    h_len = max(1e-6, float(np.linalg.norm(h_vec)))
                    alt_ok = True
            if not alt_ok:
                row.pop("motion", None)
                row.setdefault("open", []).append({
                    "check": "axis",
                    "at": box,
                    "say": f"{name} geometry contradicts itself ({contradiction}); left resting instead of flipping",
                    "tried": 1,
                })
                out["questions"].append({
                    "about": name,
                    "ask": f"{name} appears contradictory ({contradiction}); which edge is the hinge and what opening angle?",
                    "choices": ["left hinge", "right hinge", "set angle", "skip motion"],
                    "at": box,
                })
                return out
        if not cam.get("focal_px") or cam.get("by") not in ("caller", "truth"):
            out["camera"] = {"focal_px": round(solved["focal_px"], 2), "by": "hinge"}
        hx, hy = 0.5 * (lf_ord[0] + lf_ord[1])
        sure = float(np.clip(1.0 - 2.0 * solved["residual"] - edge_err / max(20.0, h_len), 0.1, 0.99))
        row["joint"] = {
            "x": round(float(hx), 2), "y": round(float(hy), 2),
            "half": round(float(h_len / 2.0), 2), "by": "shape", "sure": round(sure, 3),
        }
        open_deg = round(solved["open_deg"], 2)
        row["motion"] = {
            **mot,
            "kind": "hinge",
            "plane": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in lf_ord],
            "size": [round(solved["aspect"], 4), 1.0],
            "open_deg": open_deg,
            "opening_plane": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in op_ord],
            "range": mot.get("range") or sorted([0.0, round(-open_deg, 2)]),
        }
        if not mot.get("range"):
            # Default range closes the door (-open_deg) and opens slightly further on the visible side
            # without crossing edge-on (unless caller explicitly requests a wider range + leaf() back face).
            import layer_motion
            step_dir = 1.0 if open_deg >= 0 else -1.0
            extra = 0.0
            range_err = None
            for cand in (30.0, 20.0, 15.0, 10.0, 5.0):
                val = round(step_dir * cand, 2)
                try:
                    row["motion"]["range"] = [min(0.0, round(-open_deg, 2), val), max(0.0, round(-open_deg, 2), val)]
                    if (
                        layer_motion.facing(out, name, {name: val}) == "front"
                        and not layer_motion.check_hinge(out, row, name, faces=True)
                    ):
                        extra = val
                        range_err = None
                        break
                except ValueError as exc:
                    range_err = str(exc)
            if range_err is not None:
                out["questions"].append({"about": name, "ask": f"{name}: hinge range check failed ({range_err})",
                                         "choices": ["set range", "check hinge plane"], "at": [0, 0, w, h]})
            a_lo, a_hi = sorted([round(-open_deg, 2), extra])
            row["motion"]["range"] = [min(0.0, a_lo), max(0.0, a_hi)]
        return out

    # 2. TURN (repeating twins, round rim, or single rotating part)
    if kind == "turn":
        if len(twins) >= 3:
            unmeasurable = [twin for twin in twins if np.count_nonzero(masks[twin]) < 4]
            if unmeasurable:
                out["questions"].append({
                    "about": name,
                    "ask": f"Too few visible pixels to fit {', '.join(unmeasurable)} as rotational twins of {name}",
                    "choices": ["supply masks", "set plane", "skip repeat"],
                    "at": [0, 0, w, h],
                })
                return out
            hub_mask = masks.get(name) if name not in twins else masks.get(row.get("parent"))
            # Check if a sibling rim mask exists (e.g. watermill rim)
            rim_mask = None
            ty, tx = np.nonzero(np.any([masks[t] for t in twins], axis=0))
            reach = max(np.ptp(tx), np.ptp(ty)) + 1
            near = [name, row.get("parent"), *(c.get("name") for c in _tree_rows(out)
                                               if c.get("parent") in (name, row.get("parent")))]
            for cname in near:
                if cname in masks and cname not in twins:
                    ell = _fit_ellipse_from_mask(masks[cname])
                    # A rim goes round these twins: the hub is too small, another wheel lies elsewhere.
                    if (ell is not None and ell["iou"] >= 0.8 and 2 * ell["a"] >= 0.6 * reach
                            and math.hypot(ell["cx"] - (tx.min() + tx.max()) / 2, ell["cy"] - (ty.min() + ty.max()) / 2) < 0.15 * reach):
                        rim_mask = masks[cname]
                        break
            fit = _fit_turn_twins(masks, twins, (h, w), hub_mask=hub_mask, rim_mask=rim_mask, known_focal=known_focal)
            if not cam.get("focal_px"):
                out["camera"] = {"focal_px": fit["focal_px"], "by": "twins"}
            row["joint"] = {
                "x": fit["center"][0], "y": fit["center"][1],
                "half": round(fit["radius"] * 0.15, 2), "by": "twins", "sure": fit["sure"],
            }
            row["motion"] = {
                **mot,
                "kind": "turn",
                "plane": fit["plane"],
                "size": fit["size"],
                "tilt_deg": fit["tilt_deg"],
                "range": mot.get("range") or [-180.0, 180.0],
            }
            row["twins"] = {"names": fit["twins"], "step": fit["step"]}
            if fit.get("out_of_plane"):
                union_tw = np.any([masks[tn] for tn in fit["twins"]], axis=0)
                yt, xt = np.nonzero(union_tw)
                tbox = [int(xt.min()), int(yt.min()), int(xt.max()) + 1, int(yt.max()) + 1] if len(xt) else [0, 0, w, h]
                row.setdefault("open", []).append({
                    "check": "twins",
                    "at": tbox,
                    "say": (f"{name} twins have 3D depth out of the wheel plane (planar IoU {fit['planar_iou']:.2f}); "
                            "a flat 2D twin copy cannot reproduce side-face thickness"),
                    "tried": 1,
                })
                out["questions"].append({
                    "about": name,
                    "ask": (f"{name} twins protrude out of the wheel plane (planar match {fit['planar_iou']:.2f}); "
                            "keep planar repeat or paint hidden side faces separately?"),
                    "choices": ["keep planar repeat", "paint hidden faces", "skip repeat"],
                    "at": tbox,
                })
            # Also propagate twins & plane info to twin children if measuring hub, or to siblings
            for tn in fit["twins"]:
                tr = _get_row(out, tn)
                tr["twins"] = {"names": fit["twins"], "step": fit["step"]}
                if tn == name:
                    continue
                if "joint" not in tr:
                    tr["joint"] = dict(row["joint"])
                if "motion" not in tr and tr.get("parent") != name:  # a spoke goes along with its wheel
                    tr["motion"] = {"kind": "turn", "plane": fit["plane"], "size": fit["size"],
                                    "tilt_deg": fit["tilt_deg"], "range": row["motion"]["range"]}
            return out

        part_mask = masks.get(name)
        if part_mask is None or not part_mask.any():
            out["questions"].append({"about": name, "ask": f"{name} has no mask to measure its turn axis",
                                     "choices": ["supply mask", "set joint"], "at": [0, 0, w, h]})
            return out
        hub_choice = row.get("hub")
        marked = [hub_choice] if isinstance(hub_choice, str) else [
            child["name"] for child in _tree_rows(out) if child["name"] != name
            and (child.get("parent") == name or row.get("parent") == child["name"])
            and (child.get("hub") is True or child.get("part") == "hub")
        ]
        if marked and (len(marked) != 1 or marked[0] == name or marked[0] not in masks or not masks[marked[0]].any()):
            from layer_own import box as mask_box

            out["questions"].append({"about": name, "ask": f"Which visible part marks the axis of {name}?",
                                     "choices": ["set a hub", "set joint"], "at": mask_box(part_mask)})
            return out
        hub_override = None
        if marked:
            hy, hx = np.nonzero(masks[marked[0]])
            hub_override = (float(hx.mean()), float(hy.mean()))
        elif isinstance(joint := row.get("joint"), dict):
            xy = (joint.get("x"), joint.get("y"))
            if all(isinstance(v, (int, float)) and math.isfinite(v) for v in xy):
                hub_override = xy  # refit the plane around an existing axis instead of relocating it
        fit = _fit_turn_rim(part_mask, (h, w), known_focal=known_focal, center_override=hub_override)
        parent_mask = _carrier_mask(tree, row, masks)
        contact = _contact_region(part_mask, parent_mask, radius=4)
        # A round wheel rim scores >= 0.88 (a rectangle/limb cylinder scores ~pi/4 = 0.785)
        b_over_a = math.cos(math.radians(fit["tilt_deg"])) if fit is not None else 0.0
        if fit is not None and fit["sure"] >= 0.88 and (parent_mask is None or contact.sum() == 0 or b_over_a >= 0.45):
            # A minor radius under 3 px at 1024 px cannot reliably identify a near-edge-on plane.
            if b_over_a < 0.05 and fit["radius"] * b_over_a < max(3.0, 3.0 * max(h, w) / REF_SIDE):
                ys, xs = np.nonzero(part_mask)
                out["questions"].append({
                    "about": name,
                    "ask": f"{name} is nearly edge-on. Give another view or specify the turn plane.",
                    "choices": ["supply another view", "set plane", "skip motion"],
                    "at": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                })
                return out
            if not cam.get("focal_px"):
                out["camera"] = {"focal_px": fit["focal_px"], "by": "shape"}
            row["joint"] = {
                "x": fit["center"][0], "y": fit["center"][1],
                "half": round(fit["radius"] * 0.15, 2), "by": "shape", "sure": fit["sure"],
            }
            row["motion"] = {
                **mot,
                "kind": "turn",
                "plane": fit["plane"],
                "size": fit["size"],
                "tilt_deg": fit["tilt_deg"],
                "range": mot.get("range") or [-180.0, 180.0],
            }
            return out
        # Non-circular turning part (e.g. limb or clock hand): pivot via centerline intersection / socket seam
        if contact.sum() >= 3:
            limb_res = _measure_limb_turn_joint(part_mask, parent_mask)
            if limb_res is not None:
                px, py, half, sure, ambig = limb_res
                if ambig:
                    ys_m, xs_m = np.nonzero(part_mask)
                    box = [int(xs_m.min()), int(ys_m.min()), int(xs_m.max()) + 1, int(ys_m.max()) + 1]
                    out["questions"].append({
                        "about": name,
                        "ask": f"{name}: {ambig}",
                        "choices": ["accept estimate", "set joint"],
                        "at": box,
                    })
            else:
                cy, cx = np.nonzero(contact)
                px, py = float(cx.mean()), float(cy.mean())
                half = max(3.0, 0.5 * float(np.hypot(np.ptp(cx), np.ptp(cy))))
                sure = 0.75
        else:
            ys, xs = np.nonzero(part_mask)
            px, py = float(xs.mean()), float(ys.mean())
            half = max(3.0, 0.25 * min(float(np.ptp(xs)), float(np.ptp(ys))))
            sure = 0.4
        row["joint"] = {"x": round(px, 2), "y": round(py, 2), "half": round(half, 2), "by": "shape", "sure": sure}
        row["motion"] = {**mot, "kind": "turn", "range": mot.get("range") or [-45.0, 45.0]}
        return out

    # 3. SLIDE, SWING, BEND, FLOW
    part_mask = masks.get(name)
    if part_mask is None or not part_mask.any():
        out["questions"].append({"about": name, "ask": f"{name} has no mask", "choices": ["supply mask"], "at": [0, 0, w, h]})
        return out
    parent_mask = _carrier_mask(tree, row, masks)
    # Never invent `motion.seconds`; preserve it (and `blend`) only when the caller/brief already supplied it.
    if kind == "slide":
        res = _measure_slide(part_mask, parent_mask)
        if res:
            row["joint"] = res["joint"]
            row["motion"] = {**res["motion"], **{k: v for k, v in mot.items() if k in ("range", "to", "seconds", "blend") and v is not None}}
    elif kind == "swing":
        res = _measure_swing(part_mask, parent_mask)
        if res:
            row["joint"] = res["joint"]
            row["motion"] = {**res["motion"], **{k: v for k, v in mot.items() if k in ("range", "plane", "size", "seconds", "blend") and v is not None}}
            if res.get("ambig"):
                ys_m, xs_m = np.nonzero(part_mask)
                box = [int(xs_m.min()), int(ys_m.min()), int(xs_m.max()) + 1, int(ys_m.max()) + 1]
                out["questions"].append({
                    "about": name,
                    "ask": f"{name}: {res['ambig']}",
                    "choices": ["accept estimate", "set joint"],
                    "at": box,
                })
    elif kind == "bend":
        res = _measure_bend(part_mask, parent_mask)
        if res:
            row["joint"] = res["joint"]
            row["motion"] = {**res["motion"], **{k: v for k, v in mot.items() if k in ("range", "line", "seconds", "blend") and v is not None}}
        elif not mot.get("line"):
            ys, xs = np.nonzero(part_mask)
            out["questions"].append({
                "about": name,
                "ask": f"{name} has too little visible shape to trace a bend. Supply a bend line or a clearer mask.",
                "choices": ["set bend line", "supply mask", "skip motion"],
                "at": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
            })
    elif kind == "flow":
        res = _measure_flow(rgb, part_mask)
        if res:
            row["motion"] = {**res["motion"], **{k: v for k, v in mot.items() if k in ("range", "line", "seconds", "blend") and v is not None}}
    else:
        ys, xs = np.nonzero(part_mask)
        box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        out["questions"].append({"about": name, "ask": f"unknown motion kind {kind!r} for {name}",
                                 "choices": ["turn", "hinge", "slide", "swing", "bend", "flow"], "at": box})
    return out


def candidates(picture, rows, tree):
    """Propose moving-part candidates as `questions` for callers that did not name motions."""
    rgb = _as_rgb(picture)
    h, w = rgb.shape[:2]
    masks = _mask_map(rows, (h, w))
    parts = {r["name"]: r for r in _tree_rows(tree)}
    questions = []
    seen_about = set()

    def bbox(m):
        ys, xs = np.nonzero(m)
        return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else [0, 0, w, h]

    # 1. Check repeating twin groups (N >= 3 siblings with similar area & radial layout)
    by_parent = {}
    for name, m in masks.items():
        if m.sum() < 50:
            continue
        r = parts.get(name, {})
        if r.get("motion"):
            continue
        key = r.get("parent") or r.get("of")
        if key:
            by_parent.setdefault(key, []).append(name)
    for parent_key, group in by_parent.items():
        if len(group) >= 3:
            lines = [info[:2] for n in group if (info := _principal_axis(masks[n])) is not None]
            c = _intersect_lines_robust(lines)
            if c is not None and -0.2 * w <= c[0] <= 1.2 * w and -0.2 * h <= c[1] <= 1.2 * h:
                # Check radial alignment: lines pass reasonably close to c
                dists = [abs(float(np.array([-d[1], d[0]]) @ (c - p))) for p, d in lines]
                sizes = [float(math.sqrt(masks[n].sum())) for n in group]
                if np.median(dists) < 0.45 * np.median(sizes):
                    union = np.any([masks[n] for n in group], axis=0)
                    questions.append({
                        "about": parent_key,
                        "ask": f"{len(group)} similar parts ({', '.join(group[:4])}) radiate from one point; do they turn together?",
                        "choices": ["turn", "fixed"],
                        "at": bbox(union),
                        "kind": "turn",
                        "twins": group,
                    })
                    seen_about.add(parent_key)
                    seen_about.update(group)

    # 2. Check hinged quadrilateral pairs sharing one straight edge
    quads = {}
    for name, m in masks.items():
        if name in seen_about or m.sum() < 200:
            continue
        r = parts.get(name, {})
        if r.get("role") in ("scene", "background", "shadow") or r.get("motion"):
            continue
        q = _extract_quad(m)
        if q is not None:
            # Verify mask fills a reasonable share of its quad (so random blobs aren't treated as doors)
            import cv2
            poly = np.zeros((h, w), np.uint8)
            cv2.fillPoly(poly, [q.astype(np.int32)], 1)
            fill_ratio = float((m & (poly > 0)).sum()) / max(1.0, float(poly.sum()))
            if fill_ratio >= 0.65:
                quads[name] = q
    qnames = list(quads)
    for i in range(len(qnames)):
        for j in range(i + 1, len(qnames)):
            a, b = qnames[i], qnames[j]
            op_o, lf_o, err = _order_hinge_quads(quads[a], quads[b])
            if op_o is not None:
                hlen = float(np.linalg.norm(op_o[1] - op_o[0]))
                if err < 0.08 * max(20.0, hlen) and hlen >= 20.0:
                    questions.append({
                        "about": b,
                        "ask": f"{b} shares a straight edge with {a}; does it swing on a hinge?",
                        "choices": ["hinge", "fixed"],
                        "at": bbox(masks[a] | masks[b]),
                        "kind": "hinge",
                        "opening": a,
                    })
                    seen_about.add(b)

    # 3. Single-part geometric signs: round rim -> turn, narrow top contact -> swing, elongated single contact -> bend
    for name, m in masks.items():
        if name in seen_about or m.sum() < 120:
            continue
        r = parts.get(name, {})
        if r.get("role") in ("scene", "background", "shadow") or r.get("motion"):
            continue
        ell = _fit_ellipse_from_mask(m)
        if ell is not None and ell["iou"] >= 0.86 and ell["b"] / max(1e-6, ell["a"]) >= 0.25:
            if not _needs_multi_view(tree, r or {"name": name}, "turn", DEFAULT_FOCAL_RATIO * w, _img_center(tree, w, h)):
                questions.append({
                    "about": name,
                    "ask": f"{name} has a round rim (fit {ell['iou']:.2f}); does it turn about its centre?",
                    "choices": ["turn", "fixed"],
                    "at": bbox(m),
                    "kind": "turn",
                })
                continue
        parent_mask = _carrier_mask(tree, r, masks)
        if parent_mask is not None and parent_mask.any():
            contact = _contact_region(m, parent_mask, radius=5)
            if contact.sum() >= 3:
                ys, xs = np.nonzero(m)
                cy, cx = np.nonzero(contact)
                p_info = _principal_axis(m)
                c_span = float(np.hypot(np.ptp(cx), np.ptp(cy)))
                m_h = max(1.0, float(ys.max() - ys.min()))
                m_w = max(1.0, float(xs.max() - xs.min()))
                # Hanging from top contact
                if cy.mean() <= ys.min() + 0.18 * m_h and c_span <= 0.35 * max(m_w, m_h):
                    questions.append({
                        "about": name,
                        "ask": f"{name} hangs from one contact on top of {r.get('parent')}; does it swing?",
                        "choices": ["swing", "bend", "fixed"],
                        "at": bbox(m),
                        "kind": "swing",
                    })
                elif p_info is not None and p_info[2] >= 3.0 * max(1.0, p_info[3]) and c_span <= 0.3 * p_info[2]:
                    questions.append({
                        "about": name,
                        "ask": f"{name} is long with one contact on {r.get('parent')}; does it bend?",
                        "choices": ["bend", "turn", "fixed"],
                        "at": bbox(m),
                        "kind": "bend",
                    })
    return questions


def _smooth_light_offset(target_lab, ref_lab, seen_mask, hole_mask):
    """Estimate smooth spatial illumination difference (target_lab - ref_lab) on `seen_mask`,
    and extrapolate smoothly across `hole_mask` so lighting stays with the place, not the part."""
    import cv2

    diff = np.where(seen_mask[..., None], target_lab - ref_lab, 0.0).astype(np.float32)
    w = seen_mask.astype(np.float32)
    # Fit a 2D linear plane (a*u + b*v + c) per Lab channel to seen pixels so lighting gradients
    # extrapolate cleanly across large occluded regions without drifting to zero!
    ys, xs = np.nonzero(seen_mask)
    h, wd = seen_mask.shape
    if len(xs) < 12:
        return np.zeros_like(target_lab, dtype=np.float32)

    X = np.column_stack([xs / max(1.0, wd), ys / max(1.0, h), np.ones(len(xs))])
    yy, xx = np.mgrid[:h, :wd]
    grid_x = (xx / max(1.0, wd)).astype(np.float32)
    grid_y = (yy / max(1.0, h)).astype(np.float32)

    plane_off = np.zeros_like(target_lab, dtype=np.float32)
    max_shift = (25.0, 12.0, 12.0)
    for ch in range(3):
        vals = (target_lab[ys, xs, ch] - ref_lab[ys, xs, ch]).astype(np.float64)
        # Robust trimmed least-squares (ignore extreme outliers like speculars, shadow edges, or mismatched parts)
        lo, hi = np.percentile(vals, [15, 85])
        ok = (vals >= lo) & (vals <= hi)
        if ok.sum() < 6:
            ok = np.ones(len(vals), bool)
        coef, *_ = np.linalg.lstsq(X[ok], vals[ok], rcond=None)
        lim = max_shift[ch]
        c_lo = max(-lim, float(lo))
        c_hi = min(lim, float(hi))
        if c_lo > c_hi:
            c_lo, c_hi = -lim, lim
        plane_off[..., ch] = np.clip(coef[0] * grid_x + coef[1] * grid_y + coef[2], c_lo, c_hi)

    # Add local residual smoothing near the hole boundary for seamless transition
    res = np.where(seen_mask[..., None], (target_lab - ref_lab) - plane_off, 0.0).astype(np.float32)
    sigma = max(4.0, 0.06 * max(h, wd))
    w_blur = cv2.GaussianBlur(w, (0, 0), sigma)
    local_res = np.zeros_like(plane_off)
    for ch in range(3):
        r_blur = cv2.GaussianBlur(res[..., ch], (0, 0), sigma)
        lim = max_shift[ch]
        local_res[..., ch] = np.clip(r_blur / np.maximum(w_blur, 1e-3), -lim, lim)
    # Taper local residual where far from seen pixels so the linear plane dominates deep in the hole
    taper = np.clip(w_blur / 0.15, 0.0, 1.0)[..., None]
    out = plane_off + local_res * taper
    for ch in range(3):
        out[..., ch] = np.clip(out[..., ch], -max_shift[ch], max_shift[ch])
    return out


def assemble_parts(picture, rows, name, finds, keep_words, depth):
    """Break a fused moving assembly `name` into its moving/structural sub-parts via `layer_parts.take_apart`.

    Filters raw `layer_parts` finds to `keep_words` (avoiding decorative splits like individual door planks)
    and returns `(updated_rows, told)`. A word may be {"say", "role"}, as in `layerfind`'s `apart`. `depth` is the picture's
    depth map: overlaps are settled by it, and it goes into the rows. The new rows enter a tree by `layer_order.resolve`.
    """
    import layer_parts

    want = {(w["say"] if isinstance(w, dict) else w).lower() for w in keep_words}
    filt = [dict(f, source="caller") for f in finds if str(f.get("word", "")).lower() in want]
    return layer_parts.take_apart(_as_rgb(picture), rows, name, list(keep_words), depth, filt)


def _local_fit_donor(src_rgb, src_mask, dst_rgb, dst_mask, hole_mask, *,
                     max_shift=8.0, max_deg=5.0, max_bend=4.0, collar_px=18):
    """Fit an approximately aligned donor `(src_rgb, src_mask)` to seen pixels around `hole_mask`.

    Drawn/illustrated twins vary by several pixels in shift, scale, angle, and stroke curve.
    1. Refines a bounded similarity transform `(dx, dy, dtheta, ds)` on the seen collar around `hole_mask`.
    2. Computes a smooth, heavily regularized local bend (optical flow on the collar diffused across `hole_mask`).
    3. Adapts Lab illumination to the destination place (`_smooth_light_offset`) and fills ONLY `hole_mask`,
       leaving every seen pixel in `dst_rgb` bit-for-bit untouched.

    Returns `(filled_rgba, made_mask, info_dict)`.
    """
    import cv2
    from scipy import ndimage
    from scipy.optimize import minimize

    h, w = dst_mask.shape
    src_m = np.asarray(src_mask, dtype=bool)
    dst_m = np.asarray(dst_mask, dtype=bool)
    hole = np.asarray(hole_mask, dtype=bool) & ~dst_m
    if not hole.any() or not src_m.any():
        return np.dstack([dst_rgb, dst_m.astype(np.uint8) * 255]), np.zeros((h, w), bool), {"score": 0.0}

    # Crop working ROI around `hole` + generous collar margin so optimization is fast and local
    hy, hx = np.nonzero(hole)
    pad = int(max(collar_px * 2, max_shift * 2 + 12))
    x0, x1 = max(0, int(hx.min()) - pad), min(w, int(hx.max()) + pad + 1)
    y0, y1 = max(0, int(hy.min()) - pad), min(h, int(hy.max()) + pad + 1)
    rw, rh = x1 - x0, y1 - y0
    if rw < 8 or rh < 8:
        return np.dstack([dst_rgb, dst_m.astype(np.uint8) * 255]), np.zeros((h, w), bool), {"score": 0.0}

    s_rgb = src_rgb[y0:y1, x0:x1]
    d_rgb = dst_rgb[y0:y1, x0:x1]
    s_m = src_m[y0:y1, x0:x1]
    d_m = dst_m[y0:y1, x0:x1]
    hl = hole[y0:y1, x0:x1]

    collar = d_m & ndimage.binary_dilation(hl, iterations=int(collar_px))
    if collar.sum() < 16:
        collar = d_m
    if collar.sum() < 8:
        return np.dstack([dst_rgb, dst_m.astype(np.uint8) * 255]), np.zeros((h, w), bool), {"score": 0.0}

    cy_c, cx_c = np.nonzero(collar)
    piv = (float(cx_c.mean()), float(cy_c.mean()))

    # Precompute normalized grayscale & edge maps for crisp ink-line + shape alignment
    s_gray = cv2.cvtColor(s_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    d_gray = cv2.cvtColor(d_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    s_edge = np.hypot(cv2.Sobel(s_gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(s_gray, cv2.CV_32F, 0, 1, ksize=3))
    d_edge = np.hypot(cv2.Sobel(d_gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(d_gray, cv2.CV_32F, 0, 1, ksize=3))
    s_edge = cv2.GaussianBlur(s_edge, (0, 0), 1.2)
    d_edge = cv2.GaussianBlur(d_edge, (0, 0), 1.2)
    s_m_f = cv2.GaussianBlur(s_m.astype(np.float32), (0, 0), 1.0)
    d_m_f = cv2.GaussianBlur(d_m.astype(np.float32), (0, 0), 1.0)

    # Collar region including a narrow outer band of ~d_m to penalize bleeding outside silhouette!
    eval_zone = ndimage.binary_dilation(hl, iterations=int(collar_px)) & ~hl
    if eval_zone.sum() < 16:
        eval_zone = collar
    ez_d_m = d_m_f[eval_zone]
    ez_d_e = d_edge[eval_zone]
    ez_d_g = d_gray[eval_zone]
    d_e_norm = float(np.linalg.norm(ez_d_e)) + 1e-6

    def sim_mat(dx, dy, ddeg, ds):
        M = cv2.getRotationMatrix2D(piv, float(ddeg), float(ds))
        M[0, 2] += float(dx)
        M[1, 2] += float(dy)
        return M

    def loss(params):
        dx, dy, ddeg, ds = params
        if abs(dx) > max_shift or abs(dy) > max_shift or abs(ddeg) > max_deg or not (0.95 <= ds <= 1.05):
            return 2.0 + 0.05 * (abs(dx) + abs(dy) + abs(ddeg))
        M = sim_mat(dx, dy, ddeg, ds)
        wm = cv2.warpAffine(s_m_f, M, (rw, rh), flags=cv2.INTER_LINEAR, borderValue=0.0)
        we = cv2.warpAffine(s_edge, M, (rw, rh), flags=cv2.INTER_LINEAR, borderValue=0.0)
        wg = cv2.warpAffine(s_gray, M, (rw, rh), flags=cv2.INTER_LINEAR, borderValue=0.0)

        w_ez = wm[eval_zone]
        inter = float(np.minimum(w_ez, ez_d_m).sum())
        union = float(np.maximum(w_ez, ez_d_m).sum()) + 1e-6
        m_iou = inter / union

        # Normalized edge correlation on collar (snaps ink outlines & wood bars!)
        we_ez = we[eval_zone]
        e_corr = float(np.dot(we_ez, ez_d_e)) / (float(np.linalg.norm(we_ez)) * d_e_norm + 1e-6)

        # Intensity agreement on overlapping seen collar
        ov = collar & (wm > 0.5)
        if ov.sum() >= 12:
            g_diff = float(np.mean(np.abs(wg[ov] - d_gray[ov])))
        else:
            g_diff = 0.5

        # Gentle prior preferring small corrections so rims never drift off their circle
        reg = 0.015 * (dx * dx + dy * dy) / max(1.0, max_shift * max_shift) + 0.05 * (ds - 1.0) ** 2
        return (1.0 - 0.50 * m_iou - 0.42 * e_corr + 0.25 * g_diff) + reg

    # Coarse grid over (dx, dy) + slight angle, then Nelder-Mead refinement
    best_p = (0.0, 0.0, 0.0, 1.0)
    best_v = loss(best_p)
    step_xy = max(3.0, max_shift / 3.0)
    for dx in np.linspace(-max_shift * 0.75, max_shift * 0.75, 5):
        for dy in np.linspace(-max_shift * 0.75, max_shift * 0.75, 5):
            v = loss((float(dx), float(dy), 0.0, 1.0))
            if v < best_v:
                best_v, best_p = v, (float(dx), float(dy), 0.0, 1.0)
    for ddeg in (-max_deg * 0.6, 0.0, max_deg * 0.6):
        v = loss((best_p[0], best_p[1], float(ddeg), 1.0))
        if v < best_v:
            best_v, best_p = v, (best_p[0], best_p[1], float(ddeg), 1.0)

    res = minimize(loss, list(best_p), method="Nelder-Mead", options={"xatol": 0.25, "fatol": 1e-4, "maxiter": 120})
    dx, dy, ddeg, ds = [float(v) for v in res.x]
    dx = float(np.clip(dx, -max_shift, max_shift))
    dy = float(np.clip(dy, -max_shift, max_shift))
    ddeg = float(np.clip(ddeg, -max_deg, max_deg))
    ds = float(np.clip(ds, 0.95, 1.05))

    M_sim = sim_mat(dx, dy, ddeg, ds)
    w_rgb = cv2.warpAffine(s_rgb, M_sim, (rw, rh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    w_m = cv2.warpAffine(s_m.astype(np.float32), M_sim, (rw, rh), flags=cv2.INTER_LINEAR, borderValue=0.0) > 0.5

    # Step B: Slight smooth bend on the collar diffused across `hole`!
    if max_bend > 0.5 and (collar & w_m).sum() >= 24 and min(rw, rh) >= 24:
        wg_u8 = cv2.cvtColor(w_rgb, cv2.COLOR_RGB2GRAY)
        dg_u8 = cv2.cvtColor(d_rgb, cv2.COLOR_RGB2GRAY)
        # Flow from dst -> src so remap(src, x + fx, y + fy) pulls src onto dst!
        flow = cv2.calcOpticalFlowFarneback(dg_u8, wg_u8, None, 0.5, 2, 13, 3, 5, 1.1, 0)
        flow = np.clip(flow, -float(max_bend), float(max_bend))
        trust = (collar & w_m).astype(np.float32)
        sigma = max(4.0, 0.35 * collar_px)
        wt = cv2.GaussianBlur(trust, (0, 0), sigma)
        fx = cv2.GaussianBlur(flow[..., 0] * trust, (0, 0), sigma) / np.maximum(wt, 1e-3)
        fy = cv2.GaussianBlur(flow[..., 1] * trust, (0, 0), sigma) / np.maximum(wt, 1e-3)
        # Taper bend smoothly to zero deep inside large holes where no collar anchors it
        taper = np.clip(wt / 0.08, 0.0, 1.0)
        fx = np.clip(fx * taper, -float(max_bend), float(max_bend))
        fy = np.clip(fy * taper, -float(max_bend), float(max_bend))
        yy_g, xx_g = np.mgrid[:rh, :rw].astype(np.float32)
        map_x = np.clip(xx_g + fx.astype(np.float32), 0, rw - 1)
        map_y = np.clip(yy_g + fy.astype(np.float32), 0, rh - 1)
        w_rgb = cv2.remap(w_rgb, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        w_m = cv2.remap(w_m.astype(np.float32), map_x, map_y, interpolation=cv2.INTER_LINEAR, borderValue=0.0) > 0.5

    # Step C: Place-bound Lab lighting adaptation on seen collar, filling ONLY `hole & w_m`
    fill_local = hl & w_m
    if not fill_local.any():
        return np.dstack([dst_rgb, dst_m.astype(np.uint8) * 255]), np.zeros((h, w), bool), {
            "score": round(max(0.0, 1.0 - float(res.fun)), 3), "dx": round(dx, 2), "dy": round(dy, 2),
            "ddeg": round(ddeg, 2), "ds": round(ds, 3), "filled_px": 0,
        }

    d_lab = cv2.cvtColor(d_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    s_lab = cv2.cvtColor(w_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    seen_ref = collar & w_m
    if seen_ref.sum() >= 16:
        off = _smooth_light_offset(d_lab, s_lab, seen_ref, fill_local)
    else:
        off = np.zeros_like(d_lab)
    patched_lab = s_lab + off
    patched_lab[..., 0] = np.clip(patched_lab[..., 0], 0.0, 100.0)
    patched_lab[..., 1:] = np.clip(patched_lab[..., 1:], -127.0, 127.0)
    patched_rgb = np.rint(np.clip(cv2.cvtColor(patched_lab, cv2.COLOR_LAB2RGB), 0.0, 1.0) * 255.0).astype(np.uint8)

    out_rgb = dst_rgb.copy()
    made_full = np.zeros((h, w), bool)
    made_full[y0:y1, x0:x1] = fill_local
    # Keep every seen pixel in `dst_rgb` 100% untouched!
    out_rgb[made_full] = patched_rgb[fill_local]
    out_a = np.where(dst_m | made_full, 255, 0).astype(np.uint8)
    score = round(float(np.clip(1.0 - res.fun, 0.0, 1.0)), 3)
    return np.dstack([out_rgb, out_a]), made_full, {
        "score": score, "dx": round(dx, 2), "dy": round(dy, 2),
        "ddeg": round(ddeg, 2), "ds": round(ds, 3), "filled_px": int(fill_local.sum()),
    }


def repeat_self(picture, mask, plane, occluder, *, step_deg=36.0, steps=None,
                max_shift=8.0, max_deg=4.5, max_bend=3.5):
    """Complete hidden sectors of a self-repeating circular wheel/rim behind `occluder`.

    Rotates unoccluded sectors of the wheel onto each covered patch in `plane`, refines a local
    `(dx, dy, dtheta, ds)` + slight bend fit against the seen collar around each occluder patch,
    adapts lighting, and keeps all seen pixels untouched.
    Returns `(rgba, made_mask, patch_infos)`.
    """
    import cv2
    from scipy import ndimage

    rgb = _as_rgb(picture)
    h, w = rgb.shape[:2]
    m = np.asarray(mask, dtype=bool)
    occ = np.asarray(occluder, dtype=bool) & ~m
    if not m.any() or not occ.any() or plane is None or len(plane) != 4:
        return np.dstack([rgb, m.astype(np.uint8) * 255]), np.zeros((h, w), bool), []

    plane = np.asarray(plane, dtype=np.float64)
    # Scale-invariant shift/bend caps relative to wheel radius so small wagon wheels never drift off-center
    wheel_r = 0.25 * (float(np.linalg.norm(plane[2] - plane[0])) + float(np.linalg.norm(plane[3] - plane[1])))
    eff_shift = float(min(max_shift, max(2.5, 0.08 * wheel_r)))
    eff_bend = float(min(max_bend, max(1.5, 0.04 * wheel_r)))
    eff_collar = int(np.clip(round(0.14 * wheel_r), 8, 22))

    src_sq = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]], dtype=np.float64)
    H = _homography(src_sq, plane)
    H_inv = np.linalg.inv(H)

    # Only inspect occluder pixels that fall inside the wheel's outer disc + tight rim margin
    th = np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False)
    circ = _apply_h(H, np.column_stack([0.55 * np.cos(th), 0.55 * np.sin(th)]))
    disc = np.zeros((h, w), np.uint8)
    cv2.fillPoly(disc, [np.rint(circ).astype(np.int32)], 1)
    reach_px = int(np.clip(round(0.08 * wheel_r), 6, 14))
    wheel_reach = (disc > 0) | ndimage.binary_dilation(m, iterations=reach_px)
    target_occ = occ & wheel_reach
    if not target_occ.any():
        return np.dstack([rgb, m.astype(np.uint8) * 255]), np.zeros((h, w), bool), []

    # Candidate rotation angles (prefer nearest angular twins first so 3D shading matches closely!)
    cand_degs = list(steps) if steps is not None else [
        float(step_deg), -float(step_deg), 2.0 * float(step_deg), -2.0 * float(step_deg), 180.0
    ]

    # Process each connected occluder patch independently so local shift/bend adapts per jet/grass clump!
    lbl, n_cc = ndimage.label(target_occ)
    cur_rgb = rgb.copy()
    cur_m = m.copy()
    made_all = np.zeros((h, w), bool)
    infos = []

    for cid in range(1, n_cc + 1):
        patch = lbl == cid
        if patch.sum() < 20:
            continue
        # Must touch or nearly touch the seen wheel
        if not (ndimage.binary_dilation(patch, iterations=6) & m).any():
            continue
        best = None
        for deg in cand_degs:
            rad = math.radians(deg)
            R = np.array([[math.cos(rad), -math.sin(rad), 0.0],
                          [math.sin(rad), math.cos(rad), 0.0],
                          [0.0, 0.0, 1.0]], dtype=np.float64)
            M = H @ R @ H_inv
            # Erode donor ONLY where it touches `occ` so occluder fringes don't bleed in
            # without shrinking clean unoccluded spokes or rim edges!
            er_it = 2 if wheel_r >= 90.0 else 1
            clean_src = m & ~ndimage.binary_dilation(occ, iterations=er_it)
            if clean_src.sum() < 40:
                clean_src = m
            d_rgb = cv2.warpPerspective(rgb, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            d_m = cv2.warpPerspective(clean_src.astype(np.float32), M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0) > 0.45
            if (d_m & patch).sum() < 12:
                continue
            cand_rgba, cand_made, info = _local_fit_donor(
                d_rgb, d_m, cur_rgb, m, patch,
                max_shift=eff_shift, max_deg=max_deg, max_bend=eff_bend, collar_px=eff_collar,
            )
            if cand_made.sum() < 12:
                continue
            # Rank by collar alignment quality + fraction of patch filled
            rank = info["score"] + 0.25 * min(1.0, cand_made.sum() / max(1.0, float(patch.sum())))
            if best is None or rank > best[0]:
                best = (rank, deg, cand_rgba, cand_made, info)
        if best is not None:
            _, deg, cand_rgba, cand_made, info = best
            new_px = cand_made & ~m
            cur_rgb[new_px] = cand_rgba[new_px, :3]
            cur_m |= new_px
            made_all |= new_px
            infos.append(dict(info, donor_deg=round(float(deg), 1)))

    return np.dstack([cur_rgb, cur_m.astype(np.uint8) * 255]), made_all, infos


def complete_hidden(picture, rows, tree, name, occluder=None, *, step_deg=None,
                    max_shift=12.0, max_deg=6.0, max_bend=5.0):
    """Complete the hidden region of moving part `name` behind foreground `occluder` by repetition,
    or hand over a clean covered-region question for `x10-alone` when no twin/mirror applies.

    1. Rotational twins (`len(twins) >= 2`): locally fits the best unoccluded twin `(dx, dy, dtheta, ds)`
       + slight bend onto `name`'s seen collar and copies its lines & place-matched colour into `occluder`.
    2. Self-repeating circular wheel (`turn` with `plane`): runs `repeat_self` using rotated sectors.
    3. Mirror-symmetric hinged leaf (`hinge` with `plane`): uses mirror completion.
    4. No twin/mirror (or remaining uncovered gap): records a clean `fill_hidden` handoff question for `x10-alone`
       naming the exact covered bounding box and returning `handoff_mask`.
    """
    import cv2
    from scipy import ndimage

    rgb = _as_rgb(picture)
    h, w = rgb.shape[:2]
    masks = _mask_map(rows, (h, w))
    out_tree = copy.deepcopy(tree) if tree else {"schema": "artpipe.parttree/1", "parts": []}
    out_tree.setdefault("questions", [])
    m = masks.get(name)
    if m is None or not m.any():
        return {"rgba": np.zeros((h, w, 4), np.uint8), "made": np.zeros((h, w), bool),
                "by": "none", "handoff_mask": np.zeros((h, w), bool), "infos": [], "tree": out_tree}

    row = _get_row(out_tree, name)
    mot = row.get("motion") or {}
    # Resolve occluder from explicit mask or `tree["orders"]`
    occ_names = []
    if occluder is None:
        occ = np.zeros((h, w), bool)
        for o in out_tree.get("orders", []):
            if o.get("behind") == name and o.get("front") in masks:
                occ |= masks[o["front"]]
                occ_names.append(o["front"])
    else:
        occ = np.asarray(occluder, dtype=bool)
        occ_names = ["foreground"]
    occ = occ & ~m
    # Only consider occluder pixels touching or near `name`
    near_occ = occ & ndimage.binary_dilation(m, iterations=28)

    if not near_occ.any():
        return {"rgba": np.dstack([rgb, m.astype(np.uint8) * 255]), "made": np.zeros((h, w), bool),
                "by": "none", "handoff_mask": np.zeros((h, w), bool), "infos": [], "tree": out_tree}

    # Find plane & twins from `row` or its parent
    plane = mot.get("plane")
    parent_row = next((r for r in _tree_rows(out_tree) if r.get("name") == row.get("parent")), {})
    if plane is None:
        plane = (parent_row.get("motion") or {}).get("plane")
    twins = _twin_names(out_tree, row, masks)
    if len(twins) < 2 and parent_row:
        twins = _twin_names(out_tree, parent_row, masks)

    # Case 1: Rotational twins (e.g. windmill sail behind leaves/fence/post)
    if len(twins) >= 2 and name in twins and plane is not None and len(plane) == 4 and all(masks[tn].any() for tn in twins):
        pl = np.asarray(plane, dtype=np.float64)
        src_sq = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]], dtype=np.float64)
        H = _homography(src_sq, pl)
        H_inv = np.linalg.inv(H)
        twin_spec = row.get("twins") or parent_row.get("twins")
        step = twin_spec.get("step") if isinstance(twin_spec, dict) else None
        tw_step = float(step or (360.0 / len(twins)))
        # Order twins clockwise around plane center
        c_pts = []
        for tn in twins:
            ty, tx = np.nonzero(masks[tn])
            p_l = _apply_h(H_inv, [float(tx.mean()), float(ty.mean())])
            c_pts.append(math.atan2(p_l[1], p_l[0]))
        ordered = [twins[i] for i in np.argsort(c_pts)]
        my_idx = ordered.index(name)

        best = None
        for k, donor_n in enumerate(ordered):
            if donor_n == name:
                continue
            deg = (my_idx - k) * tw_step
            rad = math.radians(deg)
            R = np.array([[math.cos(rad), -math.sin(rad), 0.0],
                          [math.sin(rad), math.cos(rad), 0.0],
                          [0.0, 0.0, 1.0]], dtype=np.float64)
            M = H @ R @ H_inv
            d_m = cv2.warpPerspective(masks[donor_n].astype(np.float32), M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0) > 0.5
            d_rgb = cv2.warpPerspective(rgb, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            if (d_m & near_occ).sum() < 12:
                continue
            rgba, made, info = _local_fit_donor(
                d_rgb, d_m, rgb, m, near_occ,
                max_shift=max_shift, max_deg=max_deg, max_bend=max_bend,
            )
            if made.sum() >= 12:
                rank = info["score"] + 0.25 * min(1.0, made.sum() / max(1.0, float(near_occ.sum())))
                if best is None or rank > best[0]:
                    best = (rank, donor_n, rgba, made, info)
        if best is not None:
            _, donor_n, rgba, made, info = best
            return {"rgba": rgba, "made": made, "by": "twins",
                    "handoff_mask": np.zeros((h, w), bool),
                    "infos": [dict(info, donor=donor_n)], "tree": out_tree}

    # Case 2: Self-repeating circular wheel/rim (`turn` with `plane`, e.g. waterwheel or wagon wheel)
    if mot.get("kind") == "turn" and plane is not None and len(plane) == 4:
        st = float(step_deg) if step_deg is not None else 36.0
        rgba, made, infos = repeat_self(
            rgb, m, plane, near_occ, step_deg=st,
            max_shift=max_shift, max_deg=max_deg, max_bend=max_bend,
        )
        if made.any():
            return {"rgba": rgba, "made": made, "by": "self_turn",
                    "handoff_mask": np.zeros((h, w), bool), "infos": infos, "tree": out_tree}

    # Case 3: Mirror-symmetric hinged door leaf
    if mot.get("kind") == "hinge" and plane is not None and len(plane) == 4:
        rep_p, rep_m = repeat(rgb, rows, out_tree, [name])
        made = rep_m.get(name, np.zeros((h, w), bool)) & near_occ
        if made.any():
            out_rgb = np.where(made[..., None], rep_p[name][..., :3], rgb)
            out_a = np.where(m | made, 255, 0).astype(np.uint8)
            return {"rgba": np.dstack([out_rgb, out_a]), "made": made, "by": "mirror",
                    "handoff_mask": np.zeros((h, w), bool), "infos": [{"filled_px": int(made.sum())}], "tree": out_tree}

    # Case 4: No twin or mirror can complete the hidden region -> clean handoff question for `x10-alone`!
    hy, hx = np.nonzero(near_occ)
    hbox = [int(hx.min()), int(hy.min()), int(hx.max()) + 1, int(hy.max()) + 1]
    who = ", ".join(occ_names[:3]) if occ_names else "foreground"
    out_tree["questions"].append({
        "about": name,
        "for": "x10-alone",
        "kind": "fill_hidden",
        "at": hbox,
        "ask": f"{name} has no twin or mirror for the covered region {hbox} behind {who}; hand off to x10-alone",
        "choices": ["generate covered region", "skip"],
    })
    return {"rgba": np.dstack([rgb, m.astype(np.uint8) * 255]), "made": np.zeros((h, w), bool),
            "by": "none", "handoff_mask": near_occ, "infos": [], "tree": out_tree}


def repeat(picture, rows, tree, names, *, clean_holes=False):
    """Complete repeating twins (or a single mirror-symmetric part) from what is seen of each other.

    Undoes perspective, turns all twins onto one canonical frame, takes the median of seen pixels,
    adapts lighting to each twin's own place (light stays with the place, not the part), and puts it back.
    Returns `(paint, made)` where `paint[name]` is (H, W, 4) uint8 RGBA and `made[name]` is (H, W) bool.
    """
    import cv2
    from scipy import ndimage

    rgb = _as_rgb(picture)
    h, w = rgb.shape[:2]
    masks = _mask_map(rows, (h, w))
    names = list(names)
    if not names:
        return {}, {}

    parts = {r["name"]: r for r in _tree_rows(tree)}

    # Find plane & step from tree (or parent)
    plane = None
    step_deg = 360.0 / max(1, len(names))
    size = [1.0, 1.0]
    for cand in [names[0], parts.get(names[0], {}).get("parent")]:
        r = parts.get(cand) or {}
        m = r.get("motion") or {}
        if m.get("plane") is not None and len(m["plane"]) == 4:
            plane = np.asarray(m["plane"], dtype=np.float64)
            size = m.get("size") or size
        tw = r.get("twins")
        if isinstance(tw, dict) and tw.get("step"):
            step_deg = float(tw["step"])

    # Case 1: Single mirror-symmetric part (e.g. door leaf or symmetrical shield)
    if len(names) == 1:
        name = names[0]
        m = masks.get(name, np.zeros((h, w), bool))
        if plane is None or not m.any():
            rgba = np.dstack([rgb, m.astype(np.uint8) * 255])
            return {name: rgba}, {name: np.zeros((h, w), bool)}
        # `size = [s01, s12]` where s01 is side 0->1 (height) and s12 is side 1->2 (width)
        s01, s12 = float(size[0]), float(size[1])
        # Choose canonical pixel size matching image resolution (oversampled 1.35x for crisp texture)
        side_px = max(160, int(round(max(np.linalg.norm(plane[1] - plane[0]), np.linalg.norm(plane[2] - plane[1])) * 1.35)))
        ch = max(64, int(round(side_px * (s01 / max(s01, s12)))))
        cw = max(64, int(round(side_px * (s12 / max(s01, s12)))))
        dst = np.array([[0.0, 0.0], [0.0, ch], [cw, ch], [cw, 0.0]], dtype=np.float64)
        H_to = _homography(plane, dst)
        H_back = np.linalg.inv(H_to)

        # Erode seen mask by 2 px before warping so occluder boundary fringes never bleed into the mirror source!
        clean_seen = ndimage.binary_erosion(m, iterations=2)
        if clean_seen.sum() < 40:
            clean_seen = ndimage.binary_erosion(m, iterations=1)
        if clean_seen.sum() < 20:
            clean_seen = m
        canon_rgb = cv2.warpPerspective(rgb, H_to, (cw, ch), flags=cv2.INTER_CUBIC)
        canon_seen = cv2.warpPerspective(clean_seen.astype(np.float32), H_to, (cw, ch), flags=cv2.INTER_LINEAR) > 0.85

        cur_lab = cv2.cvtColor(canon_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
        cur_seen = canon_seen.copy()
        filled_any = np.zeros((ch, cw), bool)

        # Step 1a: Horizontal mirror (left <-> right)
        mir_h_lab = cur_lab[:, ::-1]
        mir_h_seen = cur_seen[:, ::-1]
        # Detect compact asymmetric fixtures (e.g. a doorknob on one side only) so we never copy them elsewhere.
        # Blur slightly first so fine texture/wood grain phase never triggers false asymmetric spots!
        both_h = cur_seen & mir_h_seen
        asym = np.zeros((ch, cw), bool)
        if both_h.sum() >= 40:
            blur_own = cv2.GaussianBlur(cur_lab, (0, 0), 2.5)
            blur_mir = blur_own[:, ::-1]
            diff_h = np.linalg.norm(blur_own - blur_mir, axis=-1)
            thr = max(18.0, float(np.percentile(diff_h[both_h], 95)) * 1.25)
            raw_asym = both_h & (diff_h > thr)
            if raw_asym.any():
                lbl, n_cc = ndimage.label(raw_asym)
                sizes = np.bincount(lbl.ravel())[1:]
                min_cc = max(16, int(0.002 * ch * cw))
                keep = np.flatnonzero(sizes >= min_cc) + 1
                if len(keep):
                    asym = ndimage.binary_dilation(np.isin(lbl, keep), iterations=4)

        hole_h = ~cur_seen & mir_h_seen & ~asym[:, ::-1]
        if hole_h.any():
            ref_ok = both_h & ~asym
            off_h = _smooth_light_offset(cur_lab, mir_h_lab, ref_ok, hole_h) if ref_ok.sum() >= 20 else np.zeros_like(cur_lab)
            cur_lab = np.where(hole_h[..., None], mir_h_lab + off_h, cur_lab)
            cur_seen = cur_seen | hole_h
            filled_any = filled_any | hole_h

        # Step 1b: Vertical mirror (top <-> bottom) for regions where both left and right were occluded
        # Exclude asymmetric features (like a handle) from the vertical-mirror source!
        src_v_seen = cur_seen & ~asym
        mir_v_lab = cur_lab[::-1, :]
        mir_v_seen = src_v_seen[::-1, :]
        hole_v = ~cur_seen & mir_v_seen
        if hole_v.any():
            both_v = src_v_seen & mir_v_seen
            if both_v.sum() >= 40:
                off_v = _smooth_light_offset(cur_lab, mir_v_lab, both_v, hole_v)
            else:
                # Match median tone along the horizontal boundary between seen and hole
                off_v = _smooth_light_offset(cur_lab, mir_v_lab, src_v_seen, hole_v)
            cur_lab = np.where(hole_v[..., None], mir_v_lab + off_v, cur_lab)
            cur_seen = cur_seen | hole_v
            filled_any = filled_any | hole_v

        if not filled_any.any():
            rgba = np.dstack([rgb, m.astype(np.uint8) * 255])
            return {name: rgba}, {name: np.zeros((h, w), bool)}

        cur_lab[..., 0] = np.clip(cur_lab[..., 0], 0.0, 100.0)
        cur_lab[..., 1:] = np.clip(cur_lab[..., 1:], -127.0, 127.0)
        filled_rgb = np.rint(np.clip(cv2.cvtColor(cur_lab, cv2.COLOR_LAB2RGB), 0.0, 1.0) * 255.0).astype(np.uint8)

        warped_rgb = cv2.warpPerspective(filled_rgb, H_back, (w, h), flags=cv2.INTER_CUBIC)
        warped_mask = cv2.warpPerspective(cur_seen.astype(np.float32), H_back, (w, h), flags=cv2.INTER_LINEAR) > 0.5
        made_m = warped_mask & ~m
        out_rgb = np.where(made_m[..., None], warped_rgb, rgb)
        out_a = np.where(m | made_m, 255, 0).astype(np.uint8)
        return {name: np.dstack([out_rgb, out_a])}, {name: made_m}

    # Case 2: N >= 2 rotational twins (e.g. windmill sails, waterwheel paddles)
    N = len(names)
    if plane is None:
        # Measure on the fly if caller didn't run measure yet
        tmp = measure(rgb, rows, tree, names[0])
        r0 = next((r for r in _tree_rows(tmp) if r.get("name") == names[0]), {})
        plane = np.asarray((r0.get("motion") or {}).get("plane"), dtype=np.float64)
        step_deg = float((r0.get("twins") or {}).get("step") or (360.0 / N))

    # Canonical square canvas centered at (S/2, S/2) — oversampled 1.35x to keep fine stripes/grain sharp
    diag = max(float(np.linalg.norm(plane[2] - plane[0])), float(np.linalg.norm(plane[3] - plane[1])))
    S = max(256, min(1280, int(round(diag * 1.35))))
    half_s = S / 2.0
    canon_sq = np.array([[0.0, 0.0], [S, 0.0], [S, S], [0.0, S]], dtype=np.float64)
    H_plane = _homography(plane, canon_sq)

    # Order twins clockwise around projected center in canonical space
    c_centers = []
    for n in names:
        ys, xs = np.nonzero(masks[n])
        if len(xs):
            p_c = _apply_h(H_plane, [float(xs.mean()), float(ys.mean())])
            c_centers.append(math.atan2(p_c[1] - half_s, p_c[0] - half_s))
        else:
            c_centers.append(0.0)
    order = np.argsort(c_centers)
    ordered_names = [names[i] for i in order]

    # Build canonical transform T_k that rotates twin k back onto twin 0's position!
    Ts, T_invs = [], []
    canon_rgbs, canon_labs, canon_seens = [], [], []
    for k, n in enumerate(ordered_names):
        ang = -math.radians(k * step_deg)
        c, s = math.cos(ang), math.sin(ang)
        R = np.array([
            [c, -s, half_s - c * half_s + s * half_s],
            [s, c, half_s - s * half_s - c * half_s],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        T = R @ H_plane
        Ts.append(T)
        T_invs.append(np.linalg.inv(T))

        m = masks[n]
        # Erode slightly so occluder boundary fringes never contaminate the median!
        clean = ndimage.binary_erosion(m, iterations=2)
        if clean.sum() < 40:
            clean = ndimage.binary_erosion(m, iterations=1)
        if clean.sum() < 16:
            clean = m
        c_rgb = cv2.warpPerspective(rgb, T, (S, S), flags=cv2.INTER_CUBIC)
        c_seen = cv2.warpPerspective(clean.astype(np.float32), T, (S, S), flags=cv2.INTER_LINEAR) > 0.8
        canon_rgbs.append(c_rgb)
        canon_labs.append(cv2.cvtColor(c_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB))
        canon_seens.append(c_seen)

    seen_stack = np.stack(canon_seens, axis=0)         # (N, S, S)
    seen_count = seen_stack.sum(axis=0)
    # A canonical pixel belongs to the true twin shape if seen in at least 2 twins (or 1 when N==2)
    min_votes = 2 if N >= 3 else 1
    canon_shape = seen_count >= min_votes
    canon_shape = ndimage.binary_closing(canon_shape, iterations=2)

    # Compute per-pixel median in Lab across all twins that see that canonical pixel!
    lab_stack = np.stack(canon_labs, axis=0)           # (N, S, S, 3)
    ref_lab = np.zeros((S, S, 3), dtype=np.float32)
    valid = seen_count > 0
    if valid.any():
        for ch in range(3):
            vals = np.where(seen_stack[:, valid], lab_stack[:, valid, ch], np.nan)
            ref_lab[valid, ch] = np.nanmedian(vals, axis=0)
    # Fill tiny 1-2 px closed border holes in ref_lab from nearest valid pixel
    missing_ref = canon_shape & ~valid
    if missing_ref.any() and valid.any():
        _, (iy, ix) = ndimage.distance_transform_edt(~valid, return_indices=True)
        ref_lab[missing_ref] = ref_lab[iy[missing_ref], ix[missing_ref]]
        valid = valid | missing_ref

    # Reconstruct each twin: keep seen pixels untouched, paint hidden pixels with place-matched lighting!
    paint, made = {}, {}
    for k, n in enumerate(ordered_names):
        m_orig = masks[n]
        c_seen = canon_seens[k]
        hole = canon_shape & ~c_seen & valid
        if not hole.any():
            paint[n] = np.dstack([rgb, m_orig.astype(np.uint8) * 255])
            made[n] = np.zeros((h, w), bool)
            continue

        # Estimate this twin's place lighting relative to the median twin on its seen pixels
        both = c_seen & valid
        off = _smooth_light_offset(canon_labs[k], ref_lab, both, hole)
        filled_lab = np.where(hole[..., None], ref_lab + off, canon_labs[k])
        filled_lab[..., 0] = np.clip(filled_lab[..., 0], 0.0, 100.0)
        filled_lab[..., 1:] = np.clip(filled_lab[..., 1:], -127.0, 127.0)
        filled_rgb = np.rint(np.clip(cv2.cvtColor(filled_lab, cv2.COLOR_LAB2RGB), 0.0, 1.0) * 255.0).astype(np.uint8)

        # Warp back into image space
        warped_rgb = cv2.warpPerspective(filled_rgb, T_invs[k], (w, h), flags=cv2.INTER_CUBIC)
        warped_shape = cv2.warpPerspective(canon_shape.astype(np.float32), T_invs[k], (w, h), flags=cv2.INTER_LINEAR) > 0.5
        made_m = warped_shape & ~m_orig
        # Keep every seen pixel 100% exact from source; when `clean_holes=True`, drop solid-filled
        # lattice/spoke pockets that are open in the canonical twin consensus!
        base_m = (m_orig & warped_shape) if clean_holes else m_orig
        out_rgb = np.where(made_m[..., None], warped_rgb, rgb)
        out_a = np.where(base_m | made_m, 255, 0).astype(np.uint8)
        paint[n] = np.dstack([out_rgb, out_a])
        made[n] = made_m

    return paint, made


def _passes_edge_on(plane, size, focal, img_center, motion_range):
    """True if swinging the hinged leaf over `motion_range` passes edge-on to the camera."""
    rx, ry, n_view, t0, s01, s12 = _rect_pose_3d(plane, focal, size, img_center)
    lo, hi = float(motion_range[0]), float(motion_range[1])
    for deg in np.linspace(lo, hi, 37):
        rad = math.radians(float(deg))
        rx_d = math.cos(rad) * rx + math.sin(rad) * n_view
        n_d = -math.sin(rad) * rx + math.cos(rad) * n_view
        mid = t0 + 0.5 * s01 * ry + 0.5 * s12 * rx_d
        if float(n_d @ (-mid)) <= 0.02:
            return True
    return False


def leaf(picture, rows, tree, name, *, thick=None, paint=None):
    """Build a complete hinged door leaf (front completed via mirror symmetry, edge strip, and back face).

    Returns {
      "front": (H, W, 4) uint8 RGBA,
      "made": (H, W) bool mask of newly completed front pixels,
      "edge": (H, W, 4) uint8 RGBA hidden face (edge strip along latch edge),
      "back": (H, W, 4) uint8 RGBA hidden face (or None if range does not pass edge-on),
      "thick": float px,
      "passes_edge_on": bool,
      "faces": {"edge": ..., "back": ..., "thick": ...},
      "tree": updated tree,
    }.
    """
    import cv2
    from scipy import ndimage

    rgb = _as_rgb(picture)
    h, w = rgb.shape[:2]
    masks = _mask_map(rows, (h, w))
    out_tree = copy.deepcopy(tree) if tree else {"schema": "artpipe.parttree/1", "parts": []}
    row = _get_row(out_tree, name)
    mot = row.get("motion") or {}
    if mot.get("kind") != "hinge" or not mot.get("plane"):
        out_tree = measure(rgb, rows, out_tree, name)
        row = _get_row(out_tree, name)
        mot = row.get("motion") or {}

    plane = mot.get("plane")
    if not plane or len(plane) != 4:
        m = masks.get(name, np.zeros((h, w), bool))
        return {"front": np.dstack([rgb, m.astype(np.uint8) * 255]), "made": np.zeros((h, w), bool),
                "edge": None, "back": None, "thick": 0.0, "passes_edge_on": False, "faces": {}, "tree": out_tree}

    plane = np.asarray(plane, dtype=np.float64)
    size = mot.get("size") or [2.0, 1.0]
    s01, s12 = float(size[0]), float(size[1])
    focal = float((out_tree.get("camera") or {}).get("focal_px") or DEFAULT_FOCAL_RATIO * w)

    # 1. Complete front face via mirror half (left<->right), then top<->bottom or CPU smooth fill if still missing
    rep_paint, rep_made = repeat(rgb, rows, out_tree, [name])
    front = rep_paint[name]
    made = rep_made[name]

    # Check if any pixels inside the full leaf quad are still missing (e.g. both symmetric halves covered)
    quad_mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(quad_mask, [np.rint(plane).astype(np.int32)], 1)
    quad_bool = quad_mask > 0
    still_missing = quad_bool & (front[..., 3] < 128)
    if still_missing.any():
        known = (front[..., 3] > 127)
        if paint is not None:
            filled, _ = paint(front[..., :3], still_missing, row, out_tree)
            front[still_missing, :3] = filled[still_missing, :3]
        else:
            import layer_fill
            filled_rgb, _ = layer_fill.fill_pixels(front[..., :3].copy(), known, still_missing, method="smooth")
            front[still_missing, :3] = filled_rgb[still_missing]
        front[still_missing, 3] = 255
        made = made | still_missing

    # 2. Estimate thickness in px
    leaf_w_px = 0.5 * (float(np.linalg.norm(plane[3] - plane[0])) + float(np.linalg.norm(plane[2] - plane[1])))
    if thick is None:
        thick = max(4.0, round(0.06 * leaf_w_px, 1))
    else:
        thick = float(thick)

    # 3. Build edge strip layer along the latch side (plane[3] -> plane[2]), using the leaf's dominant tone
    seen_px = front[(front[..., 3] > 200), :3]
    edge_col = np.median(seen_px, axis=0) if len(seen_px) else np.array([128, 100, 80])
    # Slightly darker side-strip shading (85% of front tone)
    edge_rgb_val = np.clip(np.rint(edge_col * 0.85), 0, 255).astype(np.uint8)
    edge_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    # Narrow quad of width `thick` along the latch edge p3 -> p2
    latch_dir = plane[2] - plane[3]
    l_len = max(1e-6, float(np.linalg.norm(latch_dir)))
    out_dir = plane[3] - plane[0]
    out_dir = out_dir / max(1e-6, float(np.linalg.norm(out_dir)))
    edge_quad = np.array([
        plane[3],
        plane[2],
        plane[2] + out_dir * thick,
        plane[3] + out_dir * thick,
    ], dtype=np.float64)
    emask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(emask, [np.rint(edge_quad).astype(np.int32)], 255)
    edge_rgba[emask > 0, :3] = edge_rgb_val
    edge_rgba[..., 3] = emask

    # 4. Build back face if range passes edge-on (using piece 1's `layer_motion.facing`)
    import layer_motion

    m_range = mot.get("range") or [-45.0, 45.0]
    lo_r, hi_r = float(m_range[0]), float(m_range[1])
    passes = False
    facing_err = None
    if "parts" in out_tree:
        for deg in np.linspace(lo_r, hi_r, 37):
            try:
                if layer_motion.facing(out_tree, name, {name: float(deg)}) == "back":
                    passes = True
                    break
            except ValueError as exc:
                facing_err = f"{name}: facing not checked ({exc})"
                out_tree.setdefault("questions", []).append(
                    {"about": name, "ask": facing_err, "choices": ["fix hinge plane", "set size"], "at": [0, 0, w, h]}
                )
                passes = None
                break
    else:
        passes = _passes_edge_on(plane, size, focal, _img_center(out_tree, w, h), m_range)
    back_rgba = None
    faces = {"edge": f"{name}_edge", "thick": round(thick, 2)}
    if passes:
        # Mirror front face horizontally in canonical space (back of a panelled door mirrors its front)
        # with slightly softer ambient shading (0.92x luminance)
        cw = max(64, int(round(leaf_w_px * 1.15)))
        ch = max(64, int(round(cw * (s01 / max(1e-6, s12)))))
        dst = np.array([[0.0, 0.0], [0.0, ch], [cw, ch], [cw, 0.0]], dtype=np.float64)
        H_to = _homography(plane, dst)
        H_back = np.linalg.inv(H_to)
        c_front = cv2.warpPerspective(front, H_to, (cw, ch), flags=cv2.INTER_LINEAR)
        c_back = c_front[:, ::-1].copy()
        c_back[..., :3] = np.clip(np.rint(c_back[..., :3].astype(np.float32) * 0.92), 0, 255).astype(np.uint8)
        back_rgba = cv2.warpPerspective(c_back, H_back, (w, h), flags=cv2.INTER_LINEAR)
        faces["back"] = f"{name}_back"

    row["faces"] = faces
    return {
        "front": front,
        "made": made,
        "edge": edge_rgba,
        "back": back_rgba,
        "thick": round(thick, 2),
        "passes_edge_on": passes,
        "faces": faces,
        "tree": out_tree,
        **({"error": facing_err} if facing_err else {}),
    }

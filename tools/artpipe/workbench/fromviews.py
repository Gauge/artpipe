"""Project real surface colour from multi-view reference pictures onto an unwrapped GLB.

    python fromviews.py MODEL.glb VIEWS.json --out FOLDER [--size SIZE] [--max-shift 12] [--max-local 4] [--no-delight]

Each texel takes its colour from the view that sees it most squarely and unhidden, with soft two-band
blending across view boundaries so neither seams nor double images appear. Small misfits between shape
and picture are corrected first using the outline and strong edges, and reported. Cross-view specular
shine and lighting disagreement are removed where views overlap without inventing detail. Spots no view
saw stay marked in `source.png` and are filled from the part's own material shifted to the same tone.
Mesh geometry, normals, roughness and metal are left untouched.
"""
import argparse
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from paths import publish_new
from capabilities.retexture import mesh as retex_mesh
from capabilities.retexture import paint as retex_paint
from capabilities.retexture import raster
from depth_map import eight_bit
import glb_maps
import glbcheck
from host_info import _physical_ram_mib
import paint_join
import spatial
from workbench.sight import Sight, from_glb

cv2.setNumThreads(1)
retex_paint.THREADS = 1

FACING = 0.15       # minimum cos(theta) for a view to paint a texel
SHARE = 5.0         # exponent favouring the squarest view
EDGE_FADE = 4.0     # pixels inward from a part/silhouette edge to reach full weight
DEFAULT_SIZE = 1024
SOURCE_LEGEND = {
    "R": "winning view index 1..N (0 where unseen)",
    "G": "squareness round(cos_theta * 255) (0 where unseen)",
    "B": "255 where unseen by every view, 0 where seen",
}
DIFFUSE_PROBE = .25


def _safe_name(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_")[:120] or "part"


def _base_image(model, index):
    image = model.doc["images"][index]
    if "bufferView" not in image:
        raise ValueError("embed the base colour image as PNG, JPEG or WebP before projecting")
    view = model.doc["bufferViews"][image["bufferView"]]
    start = view.get("byteOffset", 0)
    return Image.open(io.BytesIO(memoryview(model.blob)[start:start+view["byteLength"]]))


def _atlas_groups(model):
    """Group parts by authored colour image or, for flat colours, by material."""
    doc = model.doc
    groups, order = {}, []
    for part in model.parts:
        if part.uv is None:
            raise ValueError(f"{model.path}: part {part.name!r} has no UVs (TEXCOORD_0)")
        key = ("material", part.material)
        if part.material is not None:
            pbr = doc["materials"][part.material].get("pbrMetallicRoughness", {})
            info = pbr.get("baseColorTexture")
            if info is not None:
                key = ("img", glb_maps.image_index(doc, info))
        if key not in groups:
            groups[key] = len(order)
            order.append(key)
        part.atlas = groups[key]
        part.corner_uv = part.uv[part.tris]

    sizes = []
    for kind, index in order:
        if kind == "img":
            with _base_image(model, index) as img:
                sizes.append(img.size)
        else:
            sizes.append((DEFAULT_SIZE, DEFAULT_SIZE))
    return order, sizes


def _old_material_linear(model, surface):
    """Sample each texel's existing base colour from the input GLB in linear RGB (0..1)."""
    out = np.full((len(surface.p), 3), 0.5, np.float32)
    part_of_texel = surface.part[surface.f]
    uv_texel = (surface.uv[surface.f] * surface.bary).sum(1)
    for a_idx in surface.atlas_indices:
        img = None
        for p_idx, part in enumerate(surface.parts):
            if part.atlas != a_idx:
                continue
            mine = np.flatnonzero(part_of_texel == p_idx)
            if not len(mine):
                continue
            pbr = {} if part.material is None else model.doc["materials"][part.material].get("pbrMetallicRoughness", {})
            factor = np.asarray(pbr.get("baseColorFactor", (1., 1., 1., 1.))[:3], np.float32)
            if "baseColorTexture" not in pbr:
                out[mine] = np.clip(factor, 0.0, 1.0)
                continue
            if img is None:
                with _base_image(model, glb_maps.image_index(model.doc, pbr["baseColorTexture"])) as original:
                    img = np.asarray(eight_bit(original).convert("RGB"), dtype=np.float32)
            h, w = img.shape[:2]
            sampled = raster.sample(img, uv_texel[mine, 0] * w, uv_texel[mine, 1] * h, wrap=True)
            out[mine] = retex_mesh.to_linear(sampled / 255.0) * factor
    return np.clip(out, 0.0, 1.0)


def _model_mm(surface):
    """Convert glTF surface geometry (metres, Y up, +Z front) to workbench mm (Z up, -Y front)."""
    pos_tri = from_glb(surface.pos)
    p_mm = from_glb(surface.p)
    n_mm = retex_mesh.unit(from_glb(surface.n) / 1000.0).astype(np.float32)
    flat_mm = retex_mesh.unit(from_glb(surface.flat) / 1000.0).astype(np.float32)
    return pos_tri, p_mm, n_mm, flat_mm


def _render_view(pos_tri, flat_mm, part_of_face, cam, size):
    """Rasterize the full model from `cam` into `(w, h)`, returning face, depth, owner and structural edges."""
    w, h = size
    xy, depth = cam.project(pos_tri.reshape(-1, 3))
    xy_tri = xy.reshape(-1, 3, 2)
    depth_tri = depth.reshape(-1, 3)
    face, _, _, near = raster.fill(xy_tri, (w, h), depth_tri)
    seen = face >= 0
    if cam.distance:
        # Inverse depth interpolates over the image. Convert only after rasterizing
        # so the depth tolerances below compare distances in millimetres.
        near[seen] = cam.distance * (-1.0 / near[seen] - 1.0)
    owner = np.where(seen, part_of_face[np.maximum(face, 0)], -1)

    # Structural edge map: outer silhouette + part boundaries + depth steps + normal creases
    outline = seen ^ ndimage.binary_erosion(seen, np.ones((3, 3)), border_value=0)
    part_edge = np.zeros((h, w), bool)
    part_edge[:, 1:] |= (owner[:, 1:] != owner[:, :-1]) & (seen[:, 1:] | seen[:, :-1])
    part_edge[1:, :] |= (owner[1:, :] != owner[:-1, :]) & (seen[1:, :] | seen[:-1, :])

    px_mm = 1.0 / max(cam.scale, 1e-6)
    hole = np.where(seen, near, near[seen].max() + 100.0 * px_mm if seen.any() else 0.0)
    depth_jump = (ndimage.maximum_filter(hole, 3) - ndimage.minimum_filter(hole, 3)) > 6.0 * px_mm

    nf = np.zeros((h, w, 3), np.float32)
    if seen.any():
        nf[seen] = flat_mm[face[seen]]
    crease = np.zeros((h, w), bool)
    crease[:, 1:] |= seen[:, 1:] & seen[:, :-1] & ((nf[:, 1:] * nf[:, :-1]).sum(-1) < 0.72)
    crease[1:, :] |= seen[1:, :] & seen[:-1, :] & ((nf[1:, :] * nf[:-1, :]).sum(-1) < 0.72)

    edges = (outline | part_edge | (depth_jump & seen) | crease).astype(np.float32)
    edges = cv2.GaussianBlur(edges, (0, 0), 2.0)
    mx = float(edges.max())
    if mx > 1e-6:
        edges /= mx
    return face, near, owner, edges, depth_jump


def _load_picture(path, model_mask):
    """Load picture as RGB uint8 and foreground mask (True where object is present)."""
    with Image.open(path) as raw:
        rgba = np.asarray(eight_bit(raw).convert("RGBA"))
    rgb = rgba[..., :3]
    alpha = rgba[..., 3]
    if (alpha <= 127).any():
        fg = alpha > 127
        if not fg.any():
            raise ValueError(f"{path}: no visible foreground; replace the picture or exclude it from the reference sheet")
    else:
        fg = ~retex_paint.backdrop(rgb, ~model_mask)
    return rgb, fg


def _picture_edges(rgb, fg):
    """Normalized blurred luminance edge strength inside the dilated foreground."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    region = ndimage.binary_dilation(fg, iterations=3)
    mag *= region
    if region.any():
        scale = float(np.percentile(mag[region], 96))
        if scale > 1e-6:
            mag = np.clip(mag / scale, 0.0, 1.5) / 1.5
    edges = cv2.GaussianBlur(mag, (0, 0), 2.0)
    mx = float(edges.max())
    if mx > 1e-6:
        edges /= mx
    return edges


def _shift_array(arr, dx, dy, border_val=0):
    h, w = arr.shape[:2]
    m = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], np.float32)
    interp = cv2.INTER_NEAREST if arr.dtype == np.uint8 and arr.ndim == 2 else cv2.INTER_LINEAR
    return cv2.warpAffine(arr, m, (w, h), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=border_val)


def _align_view(rgb, fg, model_mask, model_edges, *, max_shift=12, max_local=4.0):
    """Align picture to the rendered model by outline and strong edges (global shift + bounded local warp)."""
    h, w = model_mask.shape
    pic_edges = _picture_edges(rgb, fg)

    def iou(m_a, m_b):
        return float((m_a & m_b).sum()) / max(1, int((m_a | m_b).sum()))

    def score_int(dx, dy):
        # Shift picture by (+dx, +dy) to match model
        y0m, y1m = max(0, dy), min(h, h + dy)
        x0m, x1m = max(0, dx), min(w, w + dx)
        y0p, y1p = max(0, -dy), min(h, h - dy)
        x0p, x1p = max(0, -dx), min(w, w - dx)
        if y1m <= y0m or x1m <= x0m:
            return 0.0
        sm = fg[y0p:y1p, x0p:x1p]
        mm = model_mask[y0m:y1m, x0m:x1m]
        inter = int((sm & mm).sum())
        union = int(fg.sum()) + int(model_mask.sum()) - inter
        s_iou = inter / max(1, union)
        se = pic_edges[y0p:y1p, x0p:x1p]
        me = model_edges[y0m:y1m, x0m:x1m]
        denom = float(np.sqrt((se * se).sum() * (me * me).sum()))
        s_edge = float((se * me).sum()) / denom if denom > 1e-6 else 0.0
        return 0.65 * s_iou + 0.35 * s_edge

    outline_before = iou(fg, model_mask)
    best_dx, best_dy = 0, 0
    best_score = score_int(0, 0)

    if max_shift > 0:
        # Coarse grid search first so thin parts (e.g. hammer handle) never trap in a local minimum
        step = max(1, max_shift // 4)
        for dy in range(-max_shift, max_shift + 1, step):
            for dx in range(-max_shift, max_shift + 1, step):
                sc = score_int(dx, dy)
                if sc > best_score + 1e-5:
                    best_score, best_dx, best_dy = sc, dx, dy
        # Local integer refinement around best coarse match
        rad = max(2, step)
        cx, cy = best_dx, best_dy
        for dy in range(max(-max_shift, cy - rad), min(max_shift, cy + rad) + 1):
            for dx in range(max(-max_shift, cx - rad), min(max_shift, cx + rad) + 1):
                sc = score_int(dx, dy)
                if sc > best_score + 1e-5:
                    best_score, best_dx, best_dy = sc, dx, dy

        # Sub-pixel parabolic refinement along X and Y
        sx_m, sx_0, sx_p = score_int(best_dx - 1, best_dy), best_score, score_int(best_dx + 1, best_dy)
        sy_m, sy_0, sy_p = score_int(best_dx, best_dy - 1), best_score, score_int(best_dx, best_dy + 1)
        sub_x = 0.5 * (sx_m - sx_p) / (sx_m - 2 * sx_0 + sx_p) if (sx_m - 2 * sx_0 + sx_p) < -1e-6 else 0.0
        sub_y = 0.5 * (sy_m - sy_p) / (sy_m - 2 * sy_0 + sy_p) if (sy_m - 2 * sy_0 + sy_p) < -1e-6 else 0.0
        shift_x = float(best_dx + np.clip(sub_x, -0.5, 0.5))
        shift_y = float(best_dy + np.clip(sub_y, -0.5, 0.5))
    else:
        shift_x, shift_y = 0.0, 0.0

    rgb_s = _shift_array(rgb, shift_x, shift_y, border_val=(0, 0, 0))
    fg_s = _shift_array(fg.astype(np.uint8) * 255, shift_x, shift_y, border_val=0) > 127
    edges_s = _shift_array(pic_edges, shift_x, shift_y, border_val=0.0)
    outline_shift = iou(fg_s, model_mask)

    # Bounded smooth local warp for residual 1..4 px outline + edge misfits
    local_rms, local_max = 0.0, 0.0
    if max_local > 0.25 and outline_shift < 0.995 and fg_s.any() and model_mask.any():
        def sdf(mask):
            m = mask.astype(np.uint8)
            return cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)

        src_sdf = sdf(fg_s)
        dst_sdf = sdf(model_mask)
        grid = np.indices((h, w), dtype=np.float32)[::-1].transpose(1, 2, 0).copy()
        flow = np.zeros_like(grid)

        for sigma in (6.0, 3.0):
            s_blur = cv2.GaussianBlur(src_sdf, (0, 0), sigma)
            t_blur = cv2.GaussianBlur(dst_sdf, (0, 0), sigma)
            gy_s, gx_s = np.gradient(s_blur)
            grad = np.dstack((gx_s, gy_s)).astype(np.float32)
            # Edge gradient pulls picture edges onto model edges near strong structural lines
            ge_y, ge_x = np.gradient(cv2.GaussianBlur(edges_s, (0, 0), sigma))
            e_grad = np.dstack((ge_x, ge_y)).astype(np.float32)
            e_src = cv2.GaussianBlur(edges_s, (0, 0), sigma)
            e_dst = cv2.GaussianBlur(model_edges, (0, 0), sigma)

            for _ in range(2):
                uv = grid + flow
                g = cv2.remap(grad, uv, None, cv2.INTER_LINEAR)
                diff = t_blur - cv2.remap(s_blur, uv, None, cv2.INTER_LINEAR)
                step_sdf = g * np.clip(diff / ((g * g).sum(2) + 0.35), -sigma * 0.5, sigma * 0.5)[..., None]

                eg = cv2.remap(e_grad, uv, None, cv2.INTER_LINEAR)
                ediff = e_dst - cv2.remap(e_src, uv, None, cv2.INTER_LINEAR)
                e_band = np.clip((e_dst - 0.12) / 0.25, 0.0, 1.0)
                step_edge = eg * np.clip(ediff / ((eg * eg).sum(2) + 0.15), -2.0, 2.0)[..., None] * (0.35 * e_band[..., None])

                flow += cv2.GaussianBlur(step_sdf + step_edge, (0, 0), sigma)
                flow = cv2.GaussianBlur(flow, (0, 0), sigma * 0.7)

        # Taper away from silhouette/strong-edge support so flat interiors stay undistorted, and clamp strictly
        near_edge = (np.abs(dst_sdf) < 12.0) | (model_edges > 0.15)
        support = cv2.GaussianBlur(near_edge.astype(np.float32), (0, 0), 8.0)
        flow *= support[..., None]
        mag = np.linalg.norm(flow, axis=2)
        scale = np.minimum(1.0, float(max_local) / np.maximum(mag, 1e-6))
        flow *= scale[..., None]

        uv = grid + flow
        fg_w = cv2.remap(fg_s.astype(np.uint8) * 255, uv, None, cv2.INTER_LINEAR) > 127
        edges_w = cv2.remap(edges_s, uv, None, cv2.INTER_LINEAR)
        denom_s = float(np.sqrt((edges_s * edges_s).sum() * (model_edges * model_edges).sum()))
        denom_w = float(np.sqrt((edges_w * edges_w).sum() * (model_edges * model_edges).sum()))
        comb_s = 0.65 * outline_shift + 0.35 * (float((edges_s * model_edges).sum()) / denom_s if denom_s > 1e-6 else 0.0)
        comb_w = 0.65 * iou(fg_w, model_mask) + 0.35 * (float((edges_w * model_edges).sum()) / denom_w if denom_w > 1e-6 else 0.0)
        if comb_w > comb_s + 0.0005:
            rgb_s = cv2.remap(rgb_s, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            fg_s = fg_w
            active = model_mask | fg_s
            mags = np.linalg.norm(flow[active], axis=1) if active.any() else np.zeros(1)
            local_rms = float(np.sqrt(np.mean(mags ** 2)))
            local_max = float(mags.max())

    outline_after = iou(fg_s, model_mask)
    total_max = float(np.hypot(shift_x, shift_y) + local_max)
    info = {
        "shift_px": [round(shift_x, 2), round(shift_y, 2)],
        "local_rms_px": round(local_rms, 2),
        "local_max_px": round(local_max, 2),
        "misfit_max_px": round(total_max, 2),
        "outline_before": round(outline_before, 4),
        "outline_after": round(outline_after, 4),
    }
    return rgb_s, fg_s, info


def _surface_samples(rgb, x, y, depth, owner_id, near, owner, foreground, tolerance, reliability=None):
    """Renormalize bilinear taps on the same visible patch, even within a single part."""
    h,w = near.shape
    col, row = np.floor(x-.5).astype(int), np.floor(y-.5).astype(int)
    dx,dy = x-col-.5,y-row-.5
    colour = np.zeros((len(x),3),np.float32)
    support = np.zeros(len(x),np.float32)
    for ox,oy,share in ((0,0,(1-dx)*(1-dy)),(1,0,dx*(1-dy)),(0,1,(1-dx)*dy),(1,1,dx*dy)):
        xx,yy = np.clip(col+ox,0,w-1),np.clip(row+oy,0,h-1)
        same = foreground[yy,xx] & (owner[yy,xx] == owner_id)
        distance = np.abs(near[yy,xx]-depth)
        weight = share * same * np.clip(1.-distance/np.maximum(tolerance,1e-6),0.,1.)
        if reliability is not None:
            weight *= reliability[yy,xx]
        colour += rgb[yy,xx]*weight[:,None]
        support += weight
    return colour/np.maximum(support[:,None],1e-7), support


def _project_one_view(p_mm, n_mm, flat_mm, part_of_texel, cam, rgb, fg, face, near, owner, depth_jump,
                      reliability=None):
    """Sample one aligned view onto all texels with strict occlusion and part-ownership guards."""
    h, w = rgb.shape[:2]
    seen = face >= 0
    # Compute distance inside each part's own unoccluded silhouette without crossing depth steps or background
    part_border = np.zeros((h, w), bool)
    part_border[:, 1:] |= owner[:, 1:] != owner[:, :-1]
    part_border[:, :-1] |= owner[:, :-1] != owner[:, 1:]
    part_border[1:, :] |= owner[1:, :] != owner[:-1, :]
    part_border[:-1, :] |= owner[:-1, :] != owner[1:, :]

    solid = seen & fg & ~depth_jump
    inside_part = ndimage.distance_transform_edt(solid & ~part_border)

    xy, depth = cam.project(p_mm)
    x, y = xy[:, 0], xy[:, 1]
    col, row = np.floor(x).astype(int), np.floor(y).astype(int)
    ok = (col >= 0) & (row >= 0) & (col < w) & (row < h)

    # View direction from each texel toward camera eye
    px_mm = 1.0 / max(cam.scale, 1e-6)
    if cam.distance:
        depth = -(p_mm - cam.at) @ cam.back
        eye_depth = cam.distance + depth
        ok &= eye_depth > 0
        px_mm = px_mm * np.maximum(eye_depth, 0) / cam.distance
        eye = cam.at + cam.back * cam.distance
        vdir = retex_mesh.unit(eye[None, :] - p_mm)
        facing = np.minimum((n_mm * vdir).sum(1), (flat_mm * vdir).sum(1))
    else:
        facing = np.minimum(n_mm @ cam.back, flat_mm @ cam.back)
    ok &= facing > FACING

    col_c = np.clip(col, 0, w - 1)
    row_c = np.clip(row, 0, h - 1)

    slack = px_mm * (1.5 + 1.5 / np.maximum(facing, FACING))
    ok &= depth <= near[row_c, col_c] + slack
    ok &= fg[row_c, col_c]

    # Strict occlusion guard: a spot hidden by another part takes NOTHING from this view.
    ok &= owner[row_c, col_c] == part_of_texel

    m = len(p_mm)
    lin = np.zeros((m, 3), np.float32)
    weight = np.zeros(m, np.float32)
    cos_out = np.zeros(m, np.float32)

    keep = np.flatnonzero(ok)
    if len(keep):
        picked, available = _surface_samples(rgb,x[keep],y[keep],depth[keep],part_of_texel[keep],
                                               near,owner,fg,slack[keep],reliability)
        lin[keep] = retex_mesh.to_linear(np.clip(picked, 0.0, 255.0) / 255.0)
        cos_k = np.clip(facing[keep], 0.0, 1.0).astype(np.float32)
        cos_out[keep] = np.where(available > 1e-5,cos_k,0.)
        # A thin patch still contributes when it is the sole witness. Partial
        # taps and depth edges lose influence before a camera hands off.
        gap = inside_part[row_c[keep],col_c[keep]]
        border_w = np.clip((gap + .15)/EDGE_FADE,0.,1.)**2
        weight[keep] = (cos_k ** SHARE) * border_w * available
    return lin, weight, cos_out


def _luma(lin_rgb):
    return 0.2126 * lin_rgb[..., 0] + 0.7152 * lin_rgb[..., 1] + 0.0722 * lin_rgb[..., 2]


def _delight_cross_view(surface, lins, weights, facings, *, enabled=True):
    """Remove cross-view exposure shifts, specular shine and broad lighting disagreement where views overlap."""
    n = len(lins)
    m = len(surface.p)
    gains = np.ones((n, 3), np.float32)
    if not enabled or n < 2:
        return gains, {"overlap_texels": 0, "diff_before": 0.0, "diff_after": 0.0, "shine_suppressed_share": 0.0}

    # 1. Global per-view gain equalization only when two views share substantial overlap of both views,
    # so tiny grazing bevel slivers on flat two-sided objects (e.g. saw blades) cannot skew whole-view exposure.
    seen_counts = [int(((facings[i] > 0.25) & (weights[i] > 0.01)).sum()) for i in range(n)]
    rows, goals = [], []
    for i in range(n):
        for j in range(i + 1, n):
            both = (facings[i] > 0.35) & (facings[j] > 0.35) & (weights[i] > 0.02) & (weights[j] > 0.02)
            count = int(both.sum())
            min_overlap = max(1000, int(0.15 * max(seen_counts[i], seen_counts[j])))
            if count < min_overlap:
                continue
            la, lb = lins[i][both], lins[j][both]
            ra = _luma(la)
            rb = _luma(lb)
            keep = (ra > 0.02) & (rb > 0.02)
            if keep.sum() < 500:
                continue
            share_w = min(1.0, count / max(1.0, 0.35 * max(seen_counts[i], seen_counts[j])))
            log_diff = np.log(np.maximum(lb[keep], 1e-3)) - np.log(np.maximum(la[keep], 1e-3))
            r = np.zeros(n, np.float32)
            r[i], r[j] = share_w, -share_w
            rows.append(r)
            goals.append(np.median(log_diff, axis=0) * share_w)
    if rows:
        a_mat = np.vstack((np.array(rows), 0.75 * np.eye(n, dtype=np.float32)))
        b_mat = np.vstack((np.array(goals), np.zeros((n, 3), np.float32)))
        sol = np.linalg.lstsq(a_mat, b_mat, rcond=None)[0]
        gains = np.exp(np.clip(sol, -0.18, 0.18)).astype(np.float32)
        for i in range(n):
            lins[i] = np.clip(lins[i] * gains[i][None, :], 0.0, 1.0)

    # Measure cross-view luminance disagreement on overlap texels BEFORE specular & low-freq removal
    clean_masks = [(facings[i] > 0.22) & (weights[i] > 0.005) for i in range(n)]
    seen_count = sum(cm.astype(np.int32) for cm in clean_masks)
    overlap = seen_count >= 2
    overlap_idx = np.flatnonzero(overlap)
    if not len(overlap_idx):
        return gains, {"overlap_texels": 0, "diff_before": 0.0, "diff_after": 0.0, "shine_suppressed_share": 0.0}

    lumas = np.stack([np.where(clean_masks[i][overlap_idx], _luma(lins[i][overlap_idx]), np.nan) for i in range(n)], 0)
    with np.errstate(all="ignore"):
        l_min = np.nanmin(lumas, axis=0)
        l_max = np.nanmax(lumas, axis=0)
    diff_before = float(np.median(np.log(np.maximum(l_max, 0.015) / np.maximum(l_min, 0.015))))

    # 2. Specular shine suppression ONLY where views disagree:
    # A view significantly brighter than another well-facing view of the exact same 3D spot carries baked shine.
    # Attenuate smooth view-disagreeing shine blobs in 3D space (preserving sharp scratches/specks) and downweight
    # the shiny view so the non-specular view dominates without inventing pixels.
    with np.errstate(all="ignore"):
        l_ref = np.nanpercentile(lumas, 20, axis=0)
    suppressed = np.zeros(len(overlap_idx), bool)
    part_of_texel = surface.part[surface.f]

    # Precompute smooth 3D shine attenuation per view per part so fine surface details stay crisp
    raw_shine_log = [np.zeros(m, np.float32) for _ in range(n)]
    for i in range(n):
        valid_i = clean_masks[i][overlap_idx]
        if not valid_i.any():
            continue
        ratio = np.where(valid_i, lumas[i] / np.maximum(l_ref, 0.02), 1.0)
        excess = np.maximum(0.0, ratio - 1.12)
        shine_factor = np.exp(-((excess / 0.20) ** 2)).astype(np.float32)
        shine_factor = np.clip(shine_factor, 0.02, 1.0)
        suppressed |= valid_i & (shine_factor < 0.75)
        weights[i][overlap_idx[valid_i]] *= shine_factor[valid_i]
        # Attenuation log-ratio <= 0 only where this view is brighter than another clean view of the same spot
        att = np.where(ratio > 1.08, np.clip(l_ref / np.maximum(lumas[i], 0.02), 0.35, 1.0), 1.0)
        raw_shine_log[i][overlap_idx[valid_i]] = np.log(att[valid_i]).astype(np.float32)

    for label in np.unique(part_of_texel):
        at = np.flatnonzero(part_of_texel == label)
        ov_local = overlap[at]
        if ov_local.sum() < 64:
            continue
        pts = surface.p[at]
        width = float(np.ptp(pts, axis=0).max())
        if width <= 1e-6:
            continue
        soften = retex_paint._blur_surface(pts, width)
        sigma_shine = 0.06 * width
        for i in range(n):
            ov_i = ov_local & clean_masks[i][at]
            if ov_i.sum() < 32 or not (raw_shine_log[i][at] < -0.02).any():
                continue
            mask_f = ov_i.astype(np.float32)
            denom = np.maximum(soften(mask_f, sigma_shine), 1e-4)
            support = np.clip(denom * 2.5, 0.0, 1.0)
            smooth_att = np.clip(soften(raw_shine_log[i][at] * mask_f, sigma_shine) / denom, -0.85, 0.0) * support
            lins[i][at] = np.clip(lins[i][at] * np.exp(smooth_att)[:, None], 0.0, 1.0)

    # 3. Broad low-frequency shading equalization in 3D space per part over overlap regions
    total_w = sum(weights)
    target_lin = sum(c * w[:, None] for c, w in zip(lins, weights)) / np.maximum(total_w, 1e-9)[:, None]
    target_log = np.log(np.maximum(target_lin, 1e-4))

    for label in np.unique(part_of_texel):
        at = np.flatnonzero(part_of_texel == label)
        ov_local = overlap[at]
        if ov_local.sum() < 64:
            continue
        pts = surface.p[at]
        width = float(np.ptp(pts, axis=0).max())
        if width <= 1e-6:
            continue
        soften = retex_paint._blur_surface(pts, width)
        sigma = 0.14 * width
        for i in range(n):
            wi = weights[i][at]
            ov_i = ov_local & (wi > 0.005)
            if ov_i.sum() < 32:
                continue
            log_i = np.log(np.maximum(lins[i][at], 1e-4))
            delta = np.clip(target_log[at] - log_i, -0.35, 0.35)
            mask_f = ov_i.astype(np.float32)
            denom = np.maximum(soften(mask_f, sigma), 1e-4)
            # Only apply where smooth overlap support is meaningful so single-view regions are untouched
            support = np.clip(denom * 2.0, 0.0, 1.0)
            smooth_delta = np.stack([soften(delta[:, c] * mask_f, sigma) / denom for c in range(3)], -1)
            smooth_delta = np.clip(smooth_delta, -0.28, 0.28) * support[:, None]
            lins[i][at] = np.clip(lins[i][at] * np.exp(smooth_delta), 0.0, 1.0)

    lumas_after = np.stack([np.where(clean_masks[i][overlap_idx], _luma(lins[i][overlap_idx]), np.nan) for i in range(n)], 0)
    # Weighted spread after shine suppression and smooth low-frequency equalization
    w_ov = np.stack([np.where(clean_masks[i][overlap_idx], weights[i][overlap_idx], 0.0) for i in range(n)], 0)
    w_norm = w_ov / np.maximum(w_ov.sum(0, keepdims=True), 1e-9)
    log_l_after = np.where(np.isfinite(lumas_after), np.log(np.maximum(np.nan_to_num(lumas_after, nan=0.015), 0.015)), 0.0)
    w_mean = (w_norm * log_l_after).sum(0)
    diff_after = float(np.median(2.0 * np.sqrt(np.maximum((w_norm * (log_l_after - w_mean[None, :]) ** 2).sum(0), 0.0))))

    return gains, {
        "overlap_texels": int(len(overlap_idx)),
        "diff_before": round(diff_before, 4),
        "diff_after": round(diff_after, 4),
        "shine_suppressed_share": round(float(suppressed.mean()), 4),
    }


def _blend_two_band(surface, lins, weights, facings, view_pixels):
    """Blend overlapping views using Artpipe's two-band 3D surface combiner (no seams, no double images)."""
    n = len(lins)
    m = len(surface.p)
    w_stack = np.stack(weights, 0)         # (N, M)
    f_stack = np.stack(facings, 0)         # (N, M)
    total = w_stack.sum(0)
    seen = total > 1e-9

    win_idx = w_stack.argmax(0)
    win_cos = f_stack[win_idx, np.arange(m)]
    win_view = np.where(seen, win_idx + 1, 0).astype(np.uint8)
    win_cos = np.where(seen, win_cos, 0.0).astype(np.float32)

    # Start with weighted average in linear space
    colour_lin = sum(c * w[:, None] for c, w in zip(lins, weights)) / np.maximum(total, 1e-9)[:, None]

    # Apply two-band blending per part where multiple views overlap
    part_of_texel = surface.part[surface.f]
    for label in np.unique(part_of_texel):
        at = np.flatnonzero(part_of_texel == label)
        w_part = w_stack[:, at]
        common = (w_part > 1e-9).sum(0) > 1
        if not common.any():
            continue
        pts = surface.p[at]
        width = float(np.ptp(pts, axis=0).max())
        if width <= 1e-6:
            continue
        pick = w_part.argmax(0)
        # Confidence per view from facing, fading softly near grazing angles
        projected = np.maximum(f_stack[:,at] ** SHARE,1e-9)
        conf = np.clip(f_stack[:, at] / .5, 0., 1.) * np.sqrt(np.clip(w_part/projected,0.,1.))
        near = 5.0 * surface.extent / max(view_pixels, 1)
        far = paint_join.WIDE * width / 2.5
        layers = [
            (i, np.log(np.maximum(lins[i][at], 1e-5)), conf[i])
            for i in range(n)
        ]
        # Sharp high-frequency transition on winner; broad smooth low-frequency blend on shares
        shares = w_part / np.maximum(total[at], 1e-9)[None, :]
        joined_lin, src = paint_join.combine(
            pick, layers, min(near, far), far, retex_paint._blur_surface(pts, width), shares
        )
        valid = (w_part.sum(0) > 1e-9) & (src != 255)
        colour_lin[at[valid]] = np.clip(joined_lin[valid], 0.0, 1.0)

    return colour_lin, seen, win_view, win_cos


def _fill_unseen_from_material(surface, colour_lin, seen, old_lin):
    """Fill unseen spots strictly from the part's own material shifted to the same linear tone."""
    out = colour_lin.copy()
    part_of_texel = surface.part[surface.f]

    # Global fallback tone ratio for parts that are 100% hidden (e.g. concealed internal dowels)
    if seen.any():
        glob_ratio = np.median(colour_lin[seen], axis=0) / np.maximum(np.median(old_lin[seen], axis=0), 0.02)
        glob_ratio = np.clip(glob_ratio, 0.35, 2.8).astype(np.float32)
    else:
        glob_ratio = np.ones(3, np.float32)

    tone_scales = {}
    for p_idx, part in enumerate(surface.parts):
        mine = part_of_texel == p_idx
        m_seen = mine & seen
        m_unseen = mine & ~seen
        if m_seen.sum() >= 32:
            ratio = np.median(colour_lin[m_seen], axis=0) / np.maximum(np.median(old_lin[m_seen], axis=0), 0.02)
            ratio = np.clip(ratio, 0.35, 2.8).astype(np.float32)
        else:
            ratio = glob_ratio
        tone_scales[part.name] = [round(float(v), 3) for v in ratio]
        if m_unseen.any():
            out[m_unseen] = np.clip(old_lin[m_unseen] * ratio[None, :], 0.0, 1.0)
    return out, tone_scales


def _write_glb_shared_base_color(model, atlas_images, out_path):
    """Replace ONLY base_color texture(s) in MODEL.glb while keeping shared atlas links, shape, normal and ORM intact."""
    doc = json.loads(json.dumps(model.doc))
    buffer = spatial.GLBuffer()
    buffer.data = bytearray(model.blob or b"")
    buffer.views = doc.setdefault("bufferViews", [])

    materials = doc.setdefault("materials", [])
    mat_by_atlas, defaults = {}, {}
    for part in model.parts:
        material = part.material
        if material is None:
            if part.atlas not in defaults:
                defaults[part.atlas] = len(materials)
                materials.append({})
            material = defaults[part.atlas]
            doc["meshes"][part.mesh]["primitives"][part.index]["material"] = material
        mat_by_atlas.setdefault(part.atlas, set()).add(material)

    for a_idx, pil_img in enumerate(atlas_images):
        mats = sorted(mat_by_atlas.get(a_idx, ()))
        if not mats:
            continue
        if any(materials[i].get("alphaMode", "OPAQUE") != "OPAQUE" for i in mats):
            info = materials[mats[0]].get("pbrMetallicRoughness", {}).get("baseColorTexture")
            if info is not None:
                with _base_image(model, glb_maps.image_index(model.doc, info)) as original:
                    alpha = eight_bit(original).convert("RGBA").getchannel("A").resize(pil_img.size, Image.Resampling.BILINEAR)
                pil_img = pil_img.copy()
                pil_img.putalpha(alpha)
        data, _ = glb_maps.png(pil_img)
        images = doc.setdefault("images", [])
        source = len(images)
        images.append({"bufferView": buffer.append(data), "mimeType": "image/png", "name": f"base_color_{a_idx}"})
        textures_by_sampler = {}
        for m_idx in mats:
            pbr = doc["materials"][m_idx].setdefault("pbrMetallicRoughness", {})
            prev = pbr.get("baseColorTexture", {})
            pbr["baseColorTexture"] = glb_maps.with_replacement_image(doc, prev, source, textures_by_sampler)
            alpha = pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])[3]
            pbr["baseColorFactor"] = [1.0, 1.0, 1.0, alpha]

    glb_maps.compact(doc, buffer)
    buffer.write(out_path, doc)
    _, errors, _ = glbcheck.inspect_kept(out_path, [model.path], allow_open=True)
    if errors:
        raise ValueError("; ".join(errors))


def _save_part_maps(surface, atlas_color, atlas_source, seen, win_view, tone_scales, view_names, out_dir,
                    filename_state=None):
    """Write per-part colour and provenance maps cropped to each part's UV bounds."""
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    part_of_texel = surface.part[surface.f]
    stats = {}
    next_number, used_names = filename_state if filename_state is not None else ({}, set())

    for p_idx, part in enumerate(surface.parts):
        mine = np.flatnonzero(part_of_texel == p_idx)
        a_idx = part.atlas
        w, h = surface.sizes[a_idx]
        if not len(mine):
            continue
        ys, xs = surface.y[mine], surface.x[mine]
        x0, x1 = max(0, int(xs.min()) - 2), min(w, int(xs.max()) + 3)
        y0, y1 = max(0, int(ys.min()) - 2), min(h, int(ys.max()) + 3)

        mask_crop = np.zeros((y1 - y0, x1 - x0), bool)
        mask_crop[ys - y0, xs - x0] = True
        alpha_crop = np.where(mask_crop, 255, 0).astype(np.uint8)

        c_crop = np.dstack((atlas_color[a_idx][y0:y1, x0:x1], alpha_crop))
        s_crop = np.dstack((atlas_source[a_idx][y0:y1, x0:x1], alpha_crop))

        base = slug = _safe_name(part.name)
        key = base.casefold()
        number = next_number.get(key, 2)
        while slug.casefold() in used_names:
            slug = f"{base}_{number}"
            number += 1
        next_number[key] = number
        used_names.add(slug.casefold())
        c_path = parts_dir / f"{slug}_color.png"
        s_path = parts_dir / f"{slug}_source.png"
        Image.fromarray(c_crop, "RGBA").save(c_path)
        Image.fromarray(s_crop, "RGBA").save(s_path)

        m_seen = seen[mine]
        seen_share = float(m_seen.mean())
        top_view = None
        if m_seen.any():
            vals, cnts = np.unique(win_view[mine[m_seen]], return_counts=True)
            top_v = int(vals[cnts.argmax()])
            top_view = view_names[top_v - 1]
        stats[part.name] = {
            "color": str(c_path.relative_to(out_dir)),
            "source": str(s_path.relative_to(out_dir)),
            "uv_box": [x0, y0, x1, y1],
            "texels": int(len(mine)),
            "seen_share": round(seen_share, 4),
            "unseen_share": round(1.0 - seen_share, 4),
            "top_view": top_view,
            "tone_scale": tone_scales.get(part.name, [1.0, 1.0, 1.0]),
        }
    return stats


def _diffuse_renders(model_path, sheet, folder, entries, out_dir):
    from workbench.check_surface import Surface
    from workbench.sheet_render import matched_renders

    if sheet.get("lighting",{}).get("gamma") != 1:
        raise ValueError("registered diffuse projection needs a calibrated sRGB sheet with gamma 1")
    with tempfile.TemporaryDirectory(prefix=".diffuse-",dir=out_dir) as directory:
        source = Path(directory)/"model.glb"
        shutil.copyfile(model_path,source)
        frames,missing = matched_renders(source,Surface(source),sheet,folder,entries,768,4,
                                         diffuse_probe=DIFFUSE_PROBE)
    if missing:
        raise ValueError(f"could not match the diffuse lighting of sheet views: {missing}")
    return frames


def _recover_diffuse(rgb, probe):
    """Divide broad recorded illumination while preserving fine captured surface marks."""
    height,width = rgb.shape[:2]
    values = retex_mesh.to_linear(probe[...,:3].astype(np.float32)/255)
    foreground = (probe[...,3] >= 250).astype(np.float32)
    values = cv2.resize(values,(width,height),interpolation=cv2.INTER_LINEAR)
    coverage = cv2.resize(foreground,(width,height),interpolation=cv2.INTER_LINEAR)
    def smooth(a, sigma):
        return cv2.GaussianBlur(a,(0,0),sigma)

    lit = values*coverage[...,None]
    stable = np.clip(smooth(coverage,4.)*2.,0,1)
    light = smooth(lit,4.)/np.maximum(smooth(coverage,4.)[...,None],.01)
    broad = smooth(lit,12.)/np.maximum(smooth(coverage,12.)[...,None],.01)
    # The inverse is unreliable where a small registration error would cross
    # the shadow boundary. Prefer a stable witness for pigment in that patch.
    log_light = np.log(np.maximum(_luma(light),.03))
    imbalance = log_light - np.log(np.maximum(_luma(broad),.03))
    spread = cv2.dilate(log_light,np.ones((7,7),np.uint8)) - cv2.erode(log_light,np.ones((7,7),np.uint8))
    contrast = np.maximum(np.abs(imbalance),.75*spread)
    reliable = np.clip(1.15-2.7*contrast,.10,1.)*stable
    correction = np.clip(DIFFUSE_PROBE/np.maximum(light,.012),.45,4.)
    linear = retex_mesh.to_linear(rgb.astype(np.float32)/255)
    colour = retex_mesh.to_srgb(linear * (1+stable[...,None]*(correction-1))) * 255
    return colour,reliable


def _repair_jumps(model, surface, colour, doc, sheet_path, entries, out_dir, points, normals, owners):
    from workbench import finish_check, finish_jumps
    from workbench.check_surface import Surface, registered_details

    shots = [*entries,*(v for pair in registered_details(doc) for v in pair)]
    materials = np.array([p.material if p.material is not None else -1 for p in surface.parts])
    original = colour
    passes = []
    with tempfile.TemporaryDirectory(prefix=".jumps-",dir=out_dir) as tmp:
        trial = Path(tmp)/"model.glb"
        for _ in range(2):
            srgb = np.clip(np.rint(retex_mesh.to_srgb(colour)*255),0,255).astype(np.float32)
            atlas = surface.pictures(srgb)
            _write_glb_shared_base_color(model,[Image.fromarray(a,"RGB") for a in atlas],trial)
            texturing = Surface(trial)
            observations = []
            for entry in shots:
                capture = finish_check.capture(texturing,entry,sheet_path.parent,768)
                if capture is not None:
                    observations.append(capture)
            colour,report = finish_jumps.repair(observations,finish_jumps.atlas_probes(texturing,768),
                                               points,normals,materials[owners],colour)
            passes.append(report)
            if not report["changed_texels"]:
                break
    return colour,{"passes":passes,"changed_texels":int(np.any(colour!=original,axis=1).sum())}


def _projection_budget():
    available = _physical_ram_mib(available=True)
    available = 1536 * 2**20 if available is None else available * 2**20
    try:
        group = Path("/sys/fs/cgroup")
        ceiling = (group / "memory.max").read_text().strip()
        if ceiling != "max":
            remaining = int(ceiling) - int((group / "memory.current").read_text())
            available = min(available, max(0, remaining))
    except (OSError, ValueError):
        pass
    return available // 2


def _plan_atlas_batches(sizes, view_sizes, budget, *, fixed_bytes=0):
    # Reserve for one alignment image, mesh and export data, then count
    # atlas raster, sampled surface, overlapping views and blend temporaries.
    fixed = fixed_bytes + 24 * 2**20 + 192 * max(w*h for w, h in view_sizes)
    atlas_cost = [(340 + 64*len(view_sizes))*w*h for w, h in sizes]
    batches, costs = [], []
    for atlas, cost in enumerate(atlas_cost):
        if fixed + cost > budget:
            raise ValueError(f"projection atlas {atlas + 1} needs an estimated {(fixed+cost)/2**20:.0f} MiB "
                             f"above the {budget/2**20:.0f} MiB free-memory budget; lower --size or use smaller reference pictures")
        if not batches or fixed + costs[-1] + cost > budget:
            batches.append([])
            costs.append(0)
        batches[-1].append(atlas)
        costs[-1] += cost
    return batches, fixed + max(costs, default=0)


def _atlas_name(kind, atlas, sizes):
    return f"{kind}_{atlas}.png" if len(sizes) > 1 else f"{kind}.png"


def _project_batch(model, sizes, batch, views_path, views_doc, view_entries, view_sizes, out_dir, *,
                   max_shift, max_local, delight, diffuse_for, repair_jumps, filename_state):
    surface = retex_paint.Surface(model, sizes, atlas_indices=batch)
    old_lin = _old_material_linear(model, surface)
    pos_tri, p_mm, n_mm, flat_mm = _model_mm(surface)
    part_of_face = surface.part
    part_of_texel = surface.part[surface.f]

    lins, weights, facings = [], [], []
    view_reports, view_names = [], []
    max_view_px = max(max(shape) for shape in view_sizes)

    for idx, (entry, (vw, vh)) in enumerate(zip(view_entries, view_sizes), 1):
        img_path = views_path.parent / entry["image"]
        cam = Sight.read(entry, (vw, vh))
        face, near, owner, model_edges, depth_jump = _render_view(pos_tri, flat_mm, part_of_face, cam, (vw, vh))
        model_mask = face >= 0
        rgb, fg = _load_picture(img_path, model_mask)
        rgb_aligned, fg_aligned, align_info = _align_view(
            rgb, fg, model_mask, model_edges, max_shift=max_shift, max_local=max_local
        )
        reliability = None
        if diffuse_for is not None:
            rgb_aligned, reliability = _recover_diffuse(rgb_aligned, diffuse_for(idx-1))
        lin_v, w_v, cos_v = _project_one_view(
            p_mm, n_mm, flat_mm[surface.f], part_of_texel, cam, rgb_aligned, fg_aligned, face, near, owner, depth_jump,
            reliability,
        )
        lins.append(lin_v)
        weights.append(w_v)
        facings.append(cos_v)
        vname = entry.get("name") or Path(entry["image"]).stem
        view_names.append(vname)
        view_reports.append({
            "index": idx,
            "name": vname,
            "image": entry["image"],
            **align_info,
            "seen_texels": int((w_v > 1e-9).sum()),
        })

    gains, delight_report = _delight_cross_view(surface, lins, weights, facings,
                                                enabled=delight and diffuse_for is None)
    for rep, g in zip(view_reports, gains):
        rep["gain_rgb"] = [round(float(v), 3) for v in g]

    blended_lin, seen, win_view, win_cos = _blend_two_band(surface, lins, weights, facings, max_view_px)
    del lins, weights, facings
    continued, filled = retex_paint.close_edges(surface, blended_lin, seen, max_view_px)
    final_lin, tone_scales = _fill_unseen_from_material(surface, continued, filled, old_lin)
    jump_report = None
    if repair_jumps:
        final_lin,jump_report = _repair_jumps(model,surface,final_lin,views_doc,views_path,
                                               view_entries,out_dir,p_mm,n_mm,part_of_texel)
    final_srgb = np.clip(np.rint(retex_mesh.to_srgb(final_lin) * 255.0), 0, 255).astype(np.uint8)

    # Rasterize full atlas colour maps (with gutter dilation) and provenance maps
    atlas_color = dict(zip(batch, surface.pictures(final_srgb.astype(np.float32))))
    atlas_source = {}
    for a_idx in batch:
        w, h = sizes[a_idx]
        m = surface.a == a_idx
        src_img = np.zeros((h, w, 3), np.uint8)
        src_img[:, :, 2] = 255  # background/gutter outside islands stays marked unseen
        ys, xs = surface.y[m], surface.x[m]
        src_img[ys, xs, 0] = win_view[m]
        src_img[ys, xs, 1] = np.clip(np.rint(win_cos[m] * 255.0), 0, 255).astype(np.uint8)
        src_img[ys, xs, 2] = np.where(seen[m], 0, 255).astype(np.uint8)
        atlas_source[a_idx] = src_img

        c_name = _atlas_name("color", a_idx, sizes)
        s_name = _atlas_name("source", a_idx, sizes)
        Image.fromarray(atlas_color[a_idx], "RGB").save(out_dir / c_name)
        Image.fromarray(src_img, "RGB").save(out_dir / s_name)
    parts = _save_part_maps(surface, atlas_color, atlas_source, seen, win_view, tone_scales, view_names,
                            out_dir, filename_state)
    return {"texels": len(seen), "seen": int(seen.sum()), "continued": int((filled & ~seen).sum()),
            "views": view_reports, "parts": parts, "delight": delight_report, "jump_repair": jump_report}


def _saved_atlases(folder, sizes):
    for a in range(len(sizes)):
        with Image.open(folder / _atlas_name("color", a, sizes)) as image:
            yield image


def run(model_path, views_path, out_dir, *, size=None, max_shift=12, max_local=4.0, delight=True,
        registered_diffuse=False, repair_jumps=False):
    """Project multi-view pictures onto an unwrapped GLB and write colour, provenance and updated GLB."""
    model_path, views_path, out_dir = Path(model_path), Path(views_path), Path(out_dir)
    if out_dir.is_symlink() or out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"{out_dir}: choose a new or empty output folder")
    views_doc = json.loads(views_path.read_text())
    view_entries = [entry for entry in views_doc.get("views", []) if entry.get("reference", True)]
    if not view_entries:
        raise ValueError(f"{views_path}: no views listed")
    if len(view_entries) > 255:
        raise ValueError("select at most 255 reference views so the source map can record every view")
    if size is not None and int(size) < 1:
        raise ValueError("--size needs a positive pixel dimension")
    budget = _projection_budget()
    if model_path.is_file() and model_path.stat().st_size * 5 > budget:
        raise ValueError("the input GLB alone exceeds the projection memory budget; use a smaller input model")
    model = retex_mesh.load(model_path)
    if instances := retex_mesh.repeated(model):
        raise ValueError(f"instances use the same mesh: {instances[0]}")
    keys, native_sizes = _atlas_groups(model)
    sizes = native_sizes if size is None else [(int(size), int(size)) for _ in native_sizes]
    view_sizes = []
    for entry in view_entries:
        path = views_path.parent / entry["image"]
        if not path.is_file():
            raise ValueError(f"{views_path}: missing picture {path}")
        with Image.open(path) as image:
            view_sizes.append(image.size)

    fixed = 5*len(model.blob) + 400*sum(len(p.tris) for p in model.parts)
    fixed += 16*max((w*h for (kind, _), (w, h) in zip(keys, native_sizes) if kind == "img"), default=0)
    fixed += 12*sum(w*h for w, h in sizes)
    if repair_jumps:
        detail_count = sum(bool(d.get("reference", True)) for d in views_doc.get("details", ()))
        fixed += (len(view_entries) + 2*detail_count)*768**2*80
    batches, peak = _plan_atlas_batches(sizes, view_sizes, budget, fixed_bytes=fixed)
    multi_batch = len(batches) > 1
    if multi_batch and repair_jumps:
        raise ValueError("--repair-jumps needs all atlases within the projection memory budget; lower --size or run without --repair-jumps")

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".projection-", dir=out_dir.parent) as tmp:
        scratch = Path(tmp)
        stage = scratch / "result"
        stage.mkdir()
        frames = None
        if registered_diffuse and not multi_batch:
            diffuse_bytes = sum(min(w, 768)*min(h, 768)*4 for w, h in view_sizes)
            if peak + diffuse_bytes <= budget:
                frames = _diffuse_renders(model_path, views_doc, views_path.parent, view_entries, scratch)

        def diffuse_for(index):
            if frames is not None:
                return frames[index]
            cached = scratch / f"diffuse-{index}.npy"
            if not cached.is_file():
                probe = _diffuse_renders(model_path, views_doc, views_path.parent, [view_entries[index]], scratch)[0]
                np.save(cached, probe)
            return np.load(cached, mmap_mode="r")

        filename_state = {}, set()
        results = [_project_batch(model, sizes, batch, views_path, views_doc, view_entries, view_sizes, stage,
                                  max_shift=max_shift, max_local=max_local, delight=delight,
                                  diffuse_for=diffuse_for if registered_diffuse else None,
                                  repair_jumps=repair_jumps, filename_state=filename_state) for batch in batches]
        _write_glb_shared_base_color(model, _saved_atlases(stage, sizes), stage / "model.glb")
        report = _projection_report(out_dir, sizes, batches, results, budget, peak, registered_diffuse)
        (stage / "report.json").write_text(json.dumps(report, indent=2))
        if out_dir.exists():
            if out_dir.is_symlink() or any(out_dir.iterdir()):
                raise ValueError(f"{out_dir}: choose a new or empty output folder")
            for item in stage.iterdir():
                publish_new(item, out_dir / item.name)
        else:
            publish_new(stage, out_dir)
    return report


def _projection_report(out_dir, sizes, batches, results, budget, peak, registered_diffuse):
    def maps(kind):
        paths = [str(out_dir / _atlas_name(kind, a, sizes)) for a in range(len(sizes))]
        return paths[0] if len(paths) == 1 else paths

    views = [dict(view) for view in results[0]["views"]]
    if len(batches) > 1:
        for i, view in enumerate(views):
            view.pop("gain_rgb", None)
            view["seen_texels"] = sum(r["views"][i]["seen_texels"] for r in results)
            view["batch_gain_rgb"] = [r["views"][i]["gain_rgb"] for r in results]
    count = sum(row["texels"] for row in results)
    seen = sum(row["seen"] for row in results)
    continued = sum(row["continued"] for row in results)
    return {
        "ok": True,
        "model": str(out_dir / "model.glb"), "color": maps("color"), "source": maps("source"),
        "size": list(sizes[0]) if len(sizes) == 1 else [list(s) for s in sizes],
        "seen_share": round(seen/count, 4) if count else 0.0,
        "unseen_share": round((count-seen)/count, 4) if count else 1.0,
        "edge_continuation_share": round(continued/count, 4) if count else 0.0,
        "source_legend": SOURCE_LEGEND,
        "delight": results[0]["delight"] if len(batches) == 1 else {
            "scope": "within atlas batches", "batches": [r["delight"] for r in results]},
        "illumination": "registered diffuse transport" if registered_diffuse else "cross-view overlap",
        "jump_repair": results[0]["jump_repair"], "views": views,
        "parts": {part: row for result in results for part, row in result["parts"].items()},
        "memory": {"budget_mib": round(budget/2**20, 1), "estimated_peak_mib": round(peak/2**20, 1),
                   "atlas_batches": batches},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="Unwrapped GLB model")
    parser.add_argument("views", help="views.json with picture filenames and cameras")
    parser.add_argument("--out", required=True, help="Output folder")
    parser.add_argument("--size", type=int, default=None, help="Override texture map size in pixels")
    parser.add_argument("--max-shift", type=int, default=12, help="Max global alignment shift in pixels")
    parser.add_argument("--max-local", type=float, default=4.0, help="Max local outline/edge warp in pixels")
    parser.add_argument("--no-delight", action="store_true", help="Keep per-view lighting and shine as is")
    parser.add_argument("--registered-diffuse", action="store_true",
                        help="remove broad calibrated lighting for an opaque diffuse surface")
    parser.add_argument("--repair-jumps", action="store_true",
                        help="feather sharp colour jumps unsupported by multiple registered cameras")
    args = parser.parse_args(argv)
    try:
        report = run(
            args.model,
            args.views,
            args.out,
            size=args.size,
            max_shift=args.max_shift,
            max_local=args.max_local,
            delight=not args.no_delight,
            registered_diffuse=args.registered_diffuse,
            repair_jumps=args.repair_jumps,
        )
        print(json.dumps(report))
        return 0
    except (ValueError, KeyError, OSError) as err:
        print(json.dumps({"ok": False, "error": str(err)}))
        return 1


if __name__ == "__main__":
    sys.exit(main())

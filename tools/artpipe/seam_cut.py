"""Measure a narrow source/draft seam and solve it at the original pixel grid."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage, sparse
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

from call_memory import SHARED_POOL, BoundedMemory, content_key, is_missing
from layer_own import box as bounds, grow
from mask_distance import precise_distance

_SEAM_MEMORY = BoundedMemory(max_entries=12, pool=SHARED_POOL)

CROSS = ndimage.generate_binary_structure(2, 1)
EIGHT = np.ones((3, 3), bool)
PIN = 500_000


def _rgb(image):
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"))
    a = np.asarray(image, dtype=np.uint8)
    if a.ndim == 2:
        a = a[..., None]
    if a.shape[2] < 3:
        return np.repeat(a[..., :1], 3, axis=2)
    return np.ascontiguousarray(a[..., :3])


def _mask(value, shape):
    h, w = shape
    if value is None:
        return np.zeros(shape, bool)
    if isinstance(value, (str, Path)):
        with Image.open(value) as im:
            return _mask(im.convert("L"), shape)
    if isinstance(value, (tuple, list)) and len(value) == 4:
        x0, y0, x1, y1 = (int(round(v)) for v in value)
        mask = np.zeros(shape, bool)
        mask[max(0, y0):min(h, max(0, y1)), max(0, x0):min(w, max(0, x1))] = True
        return mask
    a = np.asarray(value)
    if a.ndim == 3:
        a = a[..., -1] if a.shape[2] == 4 else a[..., 0]
    selected = (a >= 128) if a.dtype == np.uint8 else (a > 0.5)
    return selected if a.shape == shape else cv2.resize(selected.astype("uint8"), (w, h), interpolation=cv2.INTER_NEAREST) > 0


def parse_seam_option(seam, shape):
    if isinstance(seam, dict):
        if seam.get("enabled") is False or str(seam.get("mode") or "").lower() in ("off", "none", "false", "hole"):
            return "off", None
        seam = next((seam[k] for k in ("band", "mask", "box") if seam.get(k) is not None), None)
    if seam is None or seam is True:
        return "auto", None
    if seam is False or (isinstance(seam, str) and seam.strip().lower() in ("off", "none", "false", "hole")):
        return "off", None
    if isinstance(seam, str) and seam.strip().lower() in ("", "auto", "on", "true", "connected"):
        return "auto", None
    if isinstance(seam, (int, float, str)):
        try:
            width = float(seam)
        except ValueError:
            if not Path(seam).is_file():
                raise ValueError(f"Unsupported seam {seam!r}; use auto, off, a width, box or mask.") from None
        else:
            if not np.isfinite(width):
                raise ValueError("Seam width must be finite.")
            return ("width", width) if width > 0 else ("off", None)
    return "mask", _mask(seam, shape)


def _lab(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32) * np.array([100 / 255, 1, 1], np.float32)


def _grad(lab):
    return np.stack([cv2.Sobel(lab, cv2.CV_32F, x, y, scale=.25) for x, y in ((1, 0), (0, 1))], axis=-1)


def _linked(pixels, seeds):
    labels, count = ndimage.label(pixels, structure=EIGHT)
    use = np.zeros(count + 1, bool)
    use[labels[seeds]] = True
    use[0] = False
    return use[labels]


def tone_pairs(source, draft, valid):
    # A constant colour shift cancels in this comparison of local structure.
    delta = source.astype(np.float32) - draft
    return valid & (np.abs(delta - cv2.blur(delta, (5, 5))).max(axis=2) <= 4)


def _anchor_shift(delta):
    # Most places have one cluster. For mixed pairs, use the most frequent
    # colour shift only if the surrounding cluster still has majority support.
    shift = np.median(delta, axis=0)
    close = np.abs(delta - shift).max(axis=1) <= 6
    if close.mean() < .7:
        _, bins, count = np.unique(np.rint(delta / 6), axis=0, return_inverse=True, return_counts=True)
        shift = np.median(delta[bins == count.argmax()], axis=0)
        close = np.abs(delta - shift).max(axis=1) <= 6
    if close.sum() < 12 or close.mean() < .7:
        return None
    shift = np.median(delta[close], axis=0)
    if np.abs(shift).max() > 85:
        return None
    noise = np.quantile(np.abs(delta[close] - shift).max(axis=1), .7)
    confidence = min(close.sum() / 30, 1.) * close.mean() / (1 + noise / 3)
    return shift, confidence


def _colour_field(anchors):
    step, radius = 4, 13
    shape = (26, 65, 65)
    field = np.zeros((*shape, 3), np.float32)
    support = np.zeros(shape, np.float32)
    for colour, shift, confidence in anchors:
        bounds = zip(np.maximum(0, np.ceil((colour - radius) / step).astype(int)),
                     np.minimum(shape, 1 + np.floor((colour + radius) / step).astype(int)))
        win = tuple(slice(lo, hi) for lo, hi in bounds)
        axes = np.ogrid[win]
        distance2 = sum((axis * step - c) ** 2 for axis, c in zip(axes, colour))
        weight = (np.maximum(1 - distance2 / radius**2, 0) ** 2 * confidence).astype(np.float32)
        field[win] += weight[..., None] * shift
        support[win] += weight
    # Low support fades the correction to zero, including at the edge of
    # the measured colours. No nearest-anchor handoff or spatial boundary.
    field /= np.maximum(support[..., None], .65)
    return field, step


def anchored(source, draft, eligible):
    stride = max(1, round(np.sqrt(eligible.size / 22000)))
    sample = eligible[::stride, ::stride]
    dft = draft[::stride, ::stride][sample]
    if len(dft) < 24:
        return draft.copy()
    delta = source[::stride, ::stride][sample].astype(np.float32) - dft
    colour = _lab(dft[:, None])[:, 0]
    _, cell = np.unique(np.floor(colour / 8), axis=0, return_inverse=True)
    order = np.argsort(cell, kind="stable")
    anchors = []
    for ids in np.split(order, np.flatnonzero(np.diff(cell[order])) + 1):
        if len(ids) >= 12 and (fit := _anchor_shift(delta[ids])) is not None:
            anchors.append((np.median(colour[ids], axis=0), *fit))
    if not any(np.any(shift) for _, shift, _ in anchors):
        return draft.copy()
    field, step = _colour_field(anchors)
    lab = _lab(draft).transpose(2, 0, 1) / step
    result = draft.astype(np.float32)
    for ch in range(3):
        result[..., ch] += ndimage.map_coordinates(field[..., ch], lab, order=1)
    return np.clip(np.rint(result), 0, 255).astype(np.uint8)


def median_tone(source, draft, cover, seen, *, pixel_art=False):
    """Temporary exposure match for registration, using the former fixed shift."""
    delta = source.astype(np.float32) - draft
    comparable = seen & ~grow(cover, 1 if pixel_art else 4) & (np.abs(delta).max(axis=2) <= 24)
    if not comparable.any():
        return draft
    shift = np.median(delta[comparable], axis=0)
    if np.abs(shift).max() < 1.2:
        return draft
    return np.clip(np.rint(draft + shift), 0, 255).astype(np.uint8)


def match_tone(src_rgb, dft_rgb, cover, seen, *, pixel_art=False):
    """Correct the draft from nearby colour pairs in unchanged paint."""
    src_rgb, dft_rgb = _rgb(src_rgb), _rgb(dft_rgb)
    valid = seen & ~grow(cover, 1 if pixel_art else 4)
    matched = anchored(src_rgb, dft_rgb, tone_pairs(src_rgb, dft_rgb, valid))
    # The median is reported for readers of join diagnostics.
    delta = matched.astype(np.int16) - dft_rgb
    peak = int(np.abs(delta).max())
    shift = np.median(delta[valid], axis=0).tolist() if peak and valid.any() else [0.] * 3
    return matched, {"applied": bool(peak), "max_shift": peak, "med_shift": shift}


def minimum_unasked_area(pixels):
    return max(120, int(.0008 * pixels))


def _small_islands(region, forbidden):
    labels, count = ndimage.label(region, structure=EIGHT)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    small = sizes < minimum_unasked_area(region.size)
    small[labels[forbidden]] = False
    for edge in (labels[0], labels[-1], labels[:, 0], labels[:, -1]):
        small[edge] = False
    small[0] = False
    return small[labels]


def _settle_islands(take, required, active, quiet):
    excluded = ~active | ~quiet
    holes = _small_islands(~take, excluded)
    islands = _small_islands(take, excluded | grow(required, 2))
    return (take | holes) & ~islands


def _cut(band, cover, draft_cost, source_cost, pair_cost):
    """An exact cut on the band; each graph vertex is one source pixel."""
    result = np.zeros_like(band)
    if not band.any():
        return result
    x0, y0, x1, y1 = bounds(grow(band, 1))
    win = np.s_[y0:y1, x0:x1]
    b, c, pair = band[win], cover[win], pair_cost[win]
    n = int(b.sum())
    ids = np.full(b.shape, -1, np.int32)
    ids[b] = np.arange(n)
    near_cover = ndimage.binary_dilation(c, CROSS)
    outer = ndimage.binary_dilation(~(b | c), CROSS) & ~near_cover
    weights = [np.rint(draft_cost[win][b]), np.where(outer[b], PIN, np.rint(source_cost[win][b]))]
    rows = [np.full(n, n), ids[b]]
    cols = [ids[b], np.full(n, n + 1)]
    for a, z in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        ok = b[a] & b[z]
        u, v = ids[a][ok], ids[z][ok]
        k = np.maximum(1, np.rint((pair[a][ok] + pair[z][ok]) / 2))
        rows.extend((u, v))
        cols.extend((v, u))
        weights.extend((k, k))
    graph = sparse.csr_matrix((np.concatenate(weights).astype(np.int32),
                               (np.concatenate(rows), np.concatenate(cols))), shape=(n + 2, n + 2))
    residual = graph - maximum_flow(graph, n, n + 1).flow
    residual.eliminate_zeros()
    result[win] = np.isin(ids, breadth_first_order(residual, n, directed=True, return_predecessors=False))
    return result


def _preview(mask):
    h, w = mask.shape
    y, x = np.nonzero(mask)
    width, height = min(w, 320), min(h, 260)
    left = max(0, min(w - width, int(np.median(x)) - width // 2)) if len(x) else 0
    top = max(0, min(h - height, int(np.median(y)) - height // 2)) if len(y) else 0
    return [left, top, left + width, top + height]


def _shadow(src, draft, grow_from, active, dark, g_src, g_dft, edge_thr, dist):
    """Report broad smooth shadows as a separate consideration for the caller."""
    normal = lambda rgb: rgb / np.maximum(rgb.sum(axis=-1, keepdims=True), 1)
    same_hue = np.linalg.norm(normal(src) - normal(draft), axis=-1) < .09
    mask = active & dark & same_hue & (g_src < edge_thr) & (g_dft < edge_thr)
    mask = ndimage.binary_opening(_linked(mask | grow_from, grow_from) & mask, iterations=2)
    if mask.sum() < 350 or np.max(dist[mask]) <= 16:
        return None
    area, where = int(mask.sum()), bounds(mask)
    return {"kind": "cover_shadow", "box": where, "pixels": area, "field": "give_to",
            "say": f"Check the cast shadow at {where}; hand it over with give_to if needed."}


def shifted_max_distance(lab_s, lab_d, radius):
    """float32 (H, W): max of bidirectional nearest Lab distance within `radius` px."""
    h, w = lab_s.shape[:2]
    radius = max(1, int(radius))
    if max(h, w) > 640 and radius >= 2:
        sh, sw = (h + 1) // 2, (w + 1) // 2
        ls = cv2.resize(lab_s, (sw, sh), interpolation=cv2.INTER_AREA)
        ld = cv2.resize(lab_d, (sw, sh), interpolation=cv2.INTER_AREA)
        res = shifted_max_distance(ls, ld, max(2, int(np.ceil(radius / 2.0))))
        return cv2.resize(res, (w, h), interpolation=cv2.INTER_NEAREST)
    d_s2d = np.full((h, w), np.inf, np.float32)
    d_d2s = np.full((h, w), np.inf, np.float32)
    r2 = radius * radius
    for dy in range(-radius, radius + 1):
        sy0, sy1 = max(0, -dy), min(h, h - dy)
        ty0, ty1 = sy0 + dy, sy1 + dy
        for dx in range(-radius, radius + 1):
            if dy * dy + dx * dx > r2:
                continue
            sx0, sx1 = max(0, -dx), min(w, w - dx)
            tx0, tx1 = sx0 + dx, sx1 + dx
            dist = np.linalg.norm(lab_s[sy0:sy1, sx0:sx1] - lab_d[ty0:ty1, tx0:tx1], axis=2)
            np.minimum(d_s2d[sy0:sy1, sx0:sx1], dist, out=d_s2d[sy0:sy1, sx0:sx1])
            np.minimum(d_d2s[ty0:ty1, tx0:tx1], dist, out=d_d2s[ty0:ty1, tx0:tx1])
    return np.maximum(d_s2d, d_d2s)


def same_within_shift(lab_s, lab_d, radius, tol):
    """bool (H, W): True where source and draft both find a matching Lab colour within `radius` px."""
    return shifted_max_distance(lab_s, lab_d, radius) <= tol


def thin_seam_rim(source, draft, mask, available=None, *, protect=None, reach=None, pixel_art=False):
    """Capture thin removed-thing rims right outside `mask` that fit neither `draft` nor
    the kept ground a few pixels further out, without taking anything that runs on into
    kept ground (staying edges, crossing lines, grain)."""
    if pixel_art:
        return np.zeros(mask.shape, dtype=bool)
    mask = np.asarray(mask, bool)
    if not mask.any():
        return np.zeros(mask.shape, dtype=bool)
    h, w = mask.shape
    if reach is None:
        reach = max(5, min(18, round(0.006 * max(h, w))))
    active = (~mask) if available is None else (np.asarray(available, bool) & ~mask)
    if protect is not None:
        active = active & ~np.asarray(protect, bool)
    if not active.any():
        return np.zeros((h, w), dtype=bool)

    ys, xs = np.nonzero(mask)
    pad = reach + max(16, reach) + 8
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)
    win = np.s_[y0:y1, x0:x1]

    m = mask[win]
    act = active[win]
    src = _rgb(source)[win]
    dft = _rgb(draft)[win]
    sh, sw = m.shape
    dist = ndimage.distance_transform_edt(~m)
    band = act & (dist > 0) & (dist <= reach)
    if not band.any():
        return np.zeros((h, w), dtype=bool)
    outer_ref = act & (dist > reach) & (dist <= reach + max(10, reach))
    if not outer_ref.any():
        return np.zeros((h, w), dtype=bool)

    lab_s, lab_d = _lab(src), _lab(dft)
    de = np.linalg.norm(lab_s - lab_d, axis=2)
    # A crisp staying edge shifted by 1 px still exists in `draft` 1 px away; a removed rim does not.
    pad_d = np.pad(lab_d, ((1, 1), (1, 1), (0, 0)), mode="edge")
    de_shift1 = de.copy()
    for dy in range(3):
        for dx in range(3):
            if dy == 1 and dx == 1:
                continue
            d_ij = np.linalg.norm(lab_s - pad_d[dy:dy + sh, dx:dx + sw], axis=2)
            np.minimum(de_shift1, d_ij, out=de_shift1)

    calm = outer_ref & (de <= 10.0)
    if not calm.any():
        calm = outer_ref & (de <= float(np.quantile(de[outer_ref], 0.50)) + 2.0)
    if not calm.any():
        return np.zeros((h, w), dtype=bool)

    # Local ground noise scale estimated strictly from calm outer ground around each point.
    k_loc = max(21, (2 * reach + 11) | 1)
    c_f = calm.astype(np.float32)
    c_n = cv2.boxFilter(c_f, -1, (k_loc, k_loc))
    grain = np.linalg.norm(lab_s - cv2.GaussianBlur(lab_s, (5, 5), 0), axis=2)
    loc_de = cv2.boxFilter(de * c_f, -1, (k_loc, k_loc)) / np.maximum(c_n, 1e-4)
    loc_gr = cv2.boxFilter(grain * c_f, -1, (k_loc, k_loc)) / np.maximum(c_n, 1e-4)
    has_c = c_n > 0.04
    if not has_c.all():
        _, n_idx = ndimage.distance_transform_edt(~has_c, return_indices=True)
        loc_de = np.where(has_c, loc_de, loc_de[n_idx[0], n_idx[1]])
        loc_gr = np.where(has_c, loc_gr, loc_gr[n_idx[0], n_idx[1]])
    local_tol = np.maximum(2.5, np.maximum(loc_de * 1.55 + 0.7, loc_gr * 2.0 + 0.8))

    # Distance to kept ground a few pixels further out (checking nearest calm pixel & its calm 4-neighbours).
    _, idx_c = ndimage.distance_transform_edt(~calm, return_indices=True)
    gy, gx = idx_c[0], idx_c[1]
    d_ground = np.linalg.norm(lab_s - lab_s[gy, gx], axis=2)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ny = np.clip(gy + dy, 0, sh - 1)
        nx = np.clip(gx + dx, 0, sw - 1)
        ok = calm[ny, nx]
        d_nb = np.linalg.norm(lab_s - lab_s[ny, nx], axis=2)
        d_ground = np.where(ok, np.minimum(d_ground, d_nb), d_ground)

    far_draft = (de > local_tol) & (de_shift1 > local_tol * 0.75)
    far_ground = d_ground > local_tol
    cand = band & far_draft & far_ground
    if not cand.any():
        return np.zeros((h, w), dtype=bool)

    # Group candidate pixels across 1-2 px AA gaps inside `band` and require attachment near `mask`.
    grouped = (ndimage.binary_closing(cand, structure=np.ones((5, 5), bool)) & band) | cand
    lbl, n_cc = ndimage.label(grouped, structure=np.ones((3, 3), bool))
    beyond = act & (dist > reach) & (dist <= reach + 6)
    # Pixels outside `m` that stand out from local smooth outer background (excluding `m` so
    # the removed thing's own colour never bleeds out into flat ground).
    out_f = (~m).astype(np.float32)
    sig_bg = max(3.0, reach * 0.5)
    bg_den = np.maximum(cv2.GaussianBlur(out_f, (0, 0), sig_bg), 1e-4)
    bg_smooth = cv2.GaussianBlur(lab_s * out_f[..., None], (0, 0), sig_bg) / bg_den[..., None]
    stand_out = act & (dist > 0) & (dist <= reach + 6) & (np.linalg.norm(lab_s - bg_smooth, axis=2) > local_tol)
    # Fast vectorized pre-filter: only components touching a `stand_out` cluster that reaches
    # `beyond` can possibly run continuously into kept ground; all others pass immediately.
    so_lbl, _ = ndimage.label(stand_out | grouped, structure=np.ones((3, 3), bool))
    beyond_so_ids = np.unique(so_lbl[beyond & (so_lbl > 0)])
    maybe_runs_on = np.isin(so_lbl, beyond_so_ids) if beyond_so_ids.size else np.zeros((sh, sw), dtype=bool)

    # Vectorized proximity filter: keep only components whose min distance to `mask` <= 3.0 px.
    near_ids = np.unique(lbl[cand & (dist <= 3.0)])
    near_ids = near_ids[near_ids > 0]
    if not near_ids.size:
        return np.zeros((h, w), dtype=bool)
    check_ids = set(np.unique(lbl[cand & maybe_runs_on]).tolist()) - {0}
    fast_ids = [int(cid) for cid in near_ids if int(cid) not in check_ids]
    keep = np.isin(lbl, fast_ids) & cand if fast_ids else np.zeros((sh, sw), dtype=bool)

    objs = ndimage.find_objects(lbl)
    for cid in sorted(check_ids):
        if cid not in near_ids:
            continue
        sl = objs[cid - 1]
        if sl is None:
            continue
        sy0 = max(0, sl[0].start - reach - 8)
        sy1 = min(sh, sl[0].stop + reach + 8)
        sx0 = max(0, sl[1].start - reach - 8)
        sx1 = min(sw, sl[1].stop + reach + 8)
        cwin = np.s_[sy0:sy1, sx0:sx1]
        comp_c = (lbl[cwin] == cid) & cand[cwin]
        if not comp_c.any():
            continue
        # Continuation guard: trace any stroke that enters `beyond` (`dist > reach`) inward by
        # its own source colour and exclude ONLY that continuing stroke (so a single crossing wire
        # stays untouched without suppressing an unrelated removed halo along the rest of the edge).
        beyond_c = beyond[cwin] & stand_out[cwin]
        if not beyond_c.any():
            keep[cwin] |= comp_c
            continue
        # Find which `beyond_c` pixels connect to `comp_c` through `stand_out | comp_c`.
        conn_w = ndimage.binary_propagation(comp_c, mask=stand_out[cwin] | comp_c, structure=np.ones((3, 3), bool))
        seed_b = beyond_c & conn_w
        if not seed_b.any():
            keep[cwin] |= comp_c
            continue
        # Trace continuing outer strokes inward step by step: each pixel is checked
        # against its immediate predecessor rather than the outer end's median colour,
        # so a crossing stroke whose colour shifts continuously stays protected end to end.
        frontier = seed_b.copy()
        visited = seed_b.copy()
        allowed = stand_out[cwin] | comp_c
        lab_c = lab_s[cwin]
        ch_w, cw_w = visited.shape
        step_tol = np.clip(local_tol[cwin] * 1.5, 8.0, 14.0)
        while frontier.any():
            nxt = np.zeros_like(visited)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    sy0_n = max(0, -dy)
                    sy1_n = min(ch_w, ch_w - dy)
                    sx0_n = max(0, -dx)
                    sx1_n = min(cw_w, cw_w - dx)
                    ty0_n, ty1_n = sy0_n + dy, sy1_n + dy
                    tx0_n, tx1_n = sx0_n + dx, sx1_n + dx
                    pair = frontier[sy0_n:sy1_n, sx0_n:sx1_n] & allowed[ty0_n:ty1_n, tx0_n:tx1_n] & ~visited[ty0_n:ty1_n, tx0_n:tx1_n]
                    if not pair.any():
                        continue
                    step_d = np.linalg.norm(
                        lab_c[ty0_n:ty1_n, tx0_n:tx1_n][pair] - lab_c[sy0_n:sy1_n, sx0_n:sx1_n][pair],
                        axis=-1,
                    )
                    ok_p = step_d <= step_tol[ty0_n:ty1_n, tx0_n:tx1_n][pair]
                    if ok_p.any():
                        py, px = np.nonzero(pair)
                        nxt[ty0_n + py[ok_p], tx0_n + px[ok_p]] = True
            visited |= nxt
            frontier = nxt
        keep[cwin] |= comp_c & ~visited

    if keep.any():
        # Include 1-px dark/AA bridge pixels strictly sandwiched between `m` and `keep` inside `band`.
        bridge = band & ~keep & ndimage.binary_dilation(m, CROSS) & ndimage.binary_dilation(keep, CROSS) & (de > local_tol * 0.6)
        keep |= bridge

    out = np.zeros((h, w), dtype=bool)
    out[win] = keep
    return out


def _under_seam(src, draft, cover, active, soft, kind, spec, *, pixel_art=False, joined=False):
    """Follow the changed paint to a shared boundary, using the same cut as whole."""
    import stay_rim
    from layer_matte import OUTLINE_NEAR

    scale = max(1., np.sqrt(cover.sum()))
    dist = ndimage.distance_transform_edt(~cover)
    if kind == "width":
        active &= dist <= spec
    if kind == "mask":
        active &= spec
    outer = active & (dist >= scale)
    tone = {"applied": False, "max_shift": 0.0, "med_shift": [0.0] * 3}
    if not joined:
        fit = active & (dist >= max(4., .1 * scale))
        draft, tone = match_tone(src, draft, cover, fit, pixel_art=pixel_art)
    delta = np.abs(src.astype(np.int16) - draft).max(axis=2)
    # A tone sample must be supported by the same picture well away from the cover.
    quiet = outer & (delta <= 16)
    lab_s, lab_d = _lab(src), _lab(draft)
    difference = lab_s - lab_d
    de = np.linalg.norm(difference, axis=2)
    noise = max(3., float(np.quantile(de[quiet], .9))) if quiet.any() else 3.
    edge = grow(cover, 1) & ~ndimage.binary_erosion(cover)
    fringe = _linked(soft, edge)
    outside = fringe & ~cover
    inside = fringe & cover
    outer_width = np.percentile(dist[outside], 90) if outside.any() else 0
    inner_width = np.percentile(ndimage.distance_transform_edt(cover)[inside], 90) if inside.any() else 0
    matte = active & (dist <= np.ceil(outer_width + min(outer_width, inner_width)))
    # A quiet route between fine texture marks is a cut too. Follow areas
    # of disagreement, leaving isolated marks outside the measured matte.
    changed = (de > noise).astype(np.float32)
    coherent = changed > 0
    if not pixel_art:
        # An alternating signed difference is usually moved/softened texture,
        # not paint that disappeared with the cover.
        local_delta = np.linalg.norm(cv2.GaussianBlur(difference, (5, 5), 0), axis=2)
        coherent &= (local_delta > noise) & (cv2.boxFilter(changed, -1, (5, 5)) > .5)
    # Beyond the immediate rim, follow a connected change whole (variant C): never cut through
    # the middle of a broad or connected real change, and keep narrow tips attached to the rim.
    # Pixel art keeps the exact connected-cell selection of 7f3a52d2a (with tone match in pixel_art_join).
    if pixel_art:
        trace = _linked(active & coherent, grow(cover, 1) | fringe) | matte
    else:
        near = max(3, round(OUTLINE_NEAR * float(np.hypot(*cover.shape))) * 2)
        shift_r = max(stay_rim.SHIFT, round(0.005 * max(cover.shape)))
        tol = noise
        real_far = coherent & (
            ~same_within_shift(lab_s, lab_d, shift_r, tol)
            | (np.linalg.norm(cv2.GaussianBlur(difference, (0, 0), 2 * shift_r), axis=2) > noise)
        )
        broad = stay_rim._open(real_far, max(2, near // 4))
        broad = _linked(real_far, broad | (real_far & (dist <= near)))
        trace = _linked(active & ((coherent & (dist <= near)) | broad), grow(cover, 1) | fringe) | matte
        thin = thin_seam_rim(src, draft, cover | trace, active, pixel_art=False)
        if thin.any():
            trace |= thin
            coherent |= thin
    note = None
    border = grow(trace) & active & ~trace
    nearby = outer & (dist <= 2 * scale)
    unfitted = np.count_nonzero(trace & (dist > scale)) > cover.sum()
    if kind == "auto" and trace.any() and (unfitted or not (border & ~coherent).any() or
                           (nearby.any() and np.count_nonzero(quiet & nearby) * 4 < nearby.sum())):
        trace &= (dist <= scale) | matte
        note = {"say": "The draft changes the texture past this place. The seam used the least difference near the front thing."}
    # Search the boundary of the connected disagreement. For a boundary
    # with comparable colour, the extra source cost favours the near cut.
    fixed = cover | matte | (trace & ~grow(~trace & ~cover, 2))
    band = active & ~fixed & grow(trace, 2)
    pins = np.where(trace & coherent, 180 * np.maximum(de - noise, 0), 0.)
    rim = fixed & ~cover
    rim |= _cut(band, fixed, pins, np.full(de.shape, 40.), 10 + 24 * np.maximum(de - noise, 0))
    return draft, rim, band, trace, tone, note, de <= noise


def _lies_on(src, draft, stays):
    """Whether most edges of what stays stand in the draft at the same pixel with the same colour: it needs no laying over.
    Edges across and edges down count each for itself, as a shift along an edge does not move it. An even tint is no shift."""
    a = src.astype(np.int16)
    off = a - draft
    if stays.any():
        off = off - np.rint(np.median(off[stays], axis=0)).astype(np.int16)
    same = np.abs(off).max(axis=2) <= 1
    across, down = np.zeros((2, *src.shape[:2]), bool)
    across[:, 1:] = np.abs(a[:, 1:] - a[:, :-1]).max(axis=2) >= 24
    down[1:] = np.abs(a[1:] - a[:-1]).max(axis=2) >= 24
    edges = [e for e in (across & stays, down & stays) if e.any()]
    return bool(edges) and all(float(same[e].mean()) > .5 for e in edges)


def find_seam(source, draft, cover, seen=None, *, protect=None, soft_cover=None,
              mode="whole", pixel_art=False, seam="auto", max_band_px=None, required=None, joined=False, extend_rim=True):
    """Keep source outside the cut and take draft throughout the cover outline.

    `joined`: `draft` came out of the join. It is neither laid over the source nor matched in colour a second time.
    A picture that already lies on the source is not moved either.
    A tight layer join can disable the extra reach of the thin rim."""
    start = time.perf_counter()
    src, draft = _rgb(source), _rgb(draft)
    native = draft
    shape = src.shape[:2]
    if draft.shape != src.shape:
        draft = cv2.resize(draft, shape[::-1], interpolation=cv2.INTER_NEAREST if pixel_art else cv2.INTER_LANCZOS4)
    cover = _mask(cover, shape)
    required = cover if required is None else _mask(required, shape)
    seen = (~cover if seen is None else _mask(seen, shape) & ~cover)
    active = seen & ~_mask(protect, shape)
    matte = _mask(soft_cover, shape)
    soft = matte & active
    kind, spec = parse_seam_option(seam, shape)
    cache_key = content_key(
        src,
        draft,
        None if native is draft else native,
        cover,
        required,
        seen,
        active,
        matte,
        kind,
        spec,
        mode,
        bool(pixel_art),
        None if max_band_px is None else float(max_band_px),
        bool(joined),
        bool(extend_rim),
    )
    cached = _SEAM_MEMORY.get(cache_key)
    if not is_missing(cached):
        cached["facts"]["elapsed_ms"] = round(1000 * (time.perf_counter() - start), 1)
        return cached
    if not joined and not pixel_art and kind != "off" and cover.any() and active.any() and not _lies_on(src, draft, active & ~cover):
        from draft_join import _register_join, _remap_draft

        mapping, _, _ = _register_join(src, draft, cover, active, ~active & ~cover, pixel_art)
        draft = _remap_draft(draft, mapping, pixel_art, native=native)
    quiet = band = trace = rim = np.zeros(shape, bool)
    width = floor = agree = med = p90 = 0.0
    note = None
    tone = {"applied": False, "max_shift": 0.0, "med_shift": [0.0] * 3}
    if mode == "under" and kind != "off" and cover.any() and active.any():
        draft, rim, band, trace, tone, note, quiet = _under_seam(
            src, draft, cover, active, matte, kind, spec, pixel_art=pixel_art, joined=joined,
        )
        if rim.any():
            width = float(ndimage.distance_transform_edt(~cover)[rim].max())
    elif kind != "off" and cover.any() and active.any():
        if not joined:
            draft, tone = match_tone(src, draft, cover, active, pixel_art=pixel_art)
        lab_s, lab_d = _lab(src), _lab(draft)
        delta = lab_s - lab_d
        de = np.linalg.norm(delta, axis=2)
        gs, gd = _grad(lab_s), _grad(lab_d)
        g_src, g_dft, g_diff = [np.sqrt(np.sum(g * g, axis=(2, 3))) for g in (gs, gd, gs - gd)]
        dist = precise_distance(cover)
        outer = seen & (dist >= 4)
        floor = min(8., float(np.quantile(de[outer], .2))) if outer.any() else 0.
        agree = max(7., 2.2 * floor + 3.5)
        edge = max(10., float(np.quantile(g_src[outer], .85))) if outer.any() else 10.
        quiet = de <= agree
        strong = max(14., 1.85 * agree)
        source_edge = (de >= agree) & (g_src > 1.55 * g_dft + 6)
        dark = delta[..., 0] < -agree
        # Follow observed dark strokes starting on the cover edge. Their own measured shape,
        # including a crossing with a draft line, sets the reach of this exception.
        ink = _linked(active & dark & (de >= strong), grow(cover) | soft)
        drift = active & (g_src > edge) & (g_dft > edge) & (g_diff > .8 * np.maximum(g_src, g_dft)) & ~ink
        changed = active & ~drift & ((de >= strong) | source_edge | ink)
        if mode == "remove":
            changed |= active & ~drift & dark
        if not pixel_art:
            # Follow smooth glow/halo disagreement on edgeless ground so the cut does not
            # slice through the middle of a soft halo and leave a circular paste step.
            rgb_diff = np.abs(src.astype(np.int16) - draft.astype(np.int16)).max(axis=2)
            floor_rgb = float(np.quantile(rgb_diff[outer], .25)) if outer.any() else 0.
            halo_rgb = max(9., floor_rgb + 5.)
            smooth_halo = active & ~drift & ((de >= agree) | (rgb_diff >= halo_rgb)) & (g_src < edge) & (g_dft < edge)
            if max_band_px is not None:
                smooth_halo &= dist <= max_band_px
            changed |= smooth_halo
            closed = ndimage.binary_closing(changed | cover, structure=CROSS)
            changed |= active & ~drift & closed & (g_dft < edge) & (de >= .72 * strong)
        seed = ((dist <= (2 if pixel_art else 5)) | soft) & ((de >= agree) | (not pixel_art and (np.abs(src.astype(np.int16) - draft.astype(np.int16)).max(axis=2) >= 9)))
        trace = _linked(changed, seed)
        if extend_rim and not pixel_art:
            thin = thin_seam_rim(src, draft, cover | trace, active, pixel_art=False)
            if max_band_px is not None:
                thin &= dist <= max_band_px
            if thin.any():
                trace |= thin
        if mode == "whole":
            note = _shadow(src, draft, trace, active, dark, g_src, g_dft, edge, dist)
        if kind == "mask":
            band = active & spec
        elif kind == "width":
            band = active & (dist <= spec)
        else:
            reach = float(np.quantile(dist[trace], .95)) if trace.any() else 0.
            pad = int(np.clip(round(.25 * reach) + (2 if pixel_art else 4), 2, 14))
            band = active & (grow(trace, pad) | (dist <= min(6, pad)) | soft)
            if max_band_px is not None:
                band &= dist <= max_band_px
        draft_cost = np.where(trace & band, 90 * np.maximum(0, de - .65 * agree) + 280, 0.)
        draft_cost[ndimage.binary_dilation(cover, CROSS) & band & seed & ~drift] = PIN
        keep = band & ((drift | ((g_src > 1.2 * edge) & ~trace)) | ~trace & (de < .75 * agree))
        source_cost = np.where(keep, np.where(drift, 4000, np.where(g_src > edge, 1500, 45)), 0)
        pair = np.clip(10 + 38 * de + 28 * g_diff + 4 * np.minimum(g_src, g_dft), 10, 20_000)
        rim = _cut(band, cover, draft_cost, source_cost, pair)
        ring = seen & (ndimage.binary_dilation(cover | rim, CROSS) ^ ndimage.binary_erosion(cover | rim, CROSS))
        if ring.any():
            med, p90 = np.quantile(de[ring], [.5, .9])
        width = float(spec) if kind == "width" else float(np.quantile(dist[band], .98)) if band.any() else 0.
    take = cover | rim
    if kind != "off" and not pixel_art and take.any():
        changeable = (active | cover) & ~_mask(protect, shape)
        if kind == "mask":
            changeable &= spec
        if kind == "width":
            changeable &= precise_distance(cover) <= spec
        if max_band_px is not None:
            changeable &= precise_distance(cover) <= max_band_px
        take = _settle_islands(take, required, changeable, quiet)
        rim = take & ~cover
    preview = _preview(rim if rim.any() else band if band.any() else cover)
    facts = dict(seam_mode=kind, band_width_px=round(width, 1), band_px=int(band.sum()), rim_px=int(rim.sum()),
                 released_protect_px=0, floor_de=round(floor, 2), agree_thr=round(agree, 2),
                 seam_med_de=round(float(med), 2), seam_p90_de=round(float(p90), 2),
                 tone=tone, preview_box=preview, shadow_note=note, elapsed_ms=round(1000 * (time.perf_counter()-start), 1))
    result = dict(out_rgb=np.where(take[..., None], draft, src), draft_matched=draft, take_draft=take,
                  rim=rim, band=band, trace_mask=trace, released_protect=np.zeros(shape, bool),
                  band_width_px=facts["band_width_px"], shadow_note=note, preview_box=preview, facts=facts)
    _SEAM_MEMORY.put(cache_key, result)
    return result


def render_band_sheet(source, before_rgb, after_rgb, cover, rim, band, *, alpha=None, box=None,
                      title="Seam band before / after (200%)"):
    src, before, after = map(_rgb, (source, before_rgb, after_rgb))
    h, w = src.shape[:2]
    cover, rim, band = (_mask(m, (h, w)) for m in (cover, rim, band))
    if box is None:
        box = _preview(rim if rim.any() else band if band.any() else cover)
    x0, y0, x1, y1 = box
    x0, y0 = max(0, min(w-1, x0)), max(0, min(h-1, y0))
    x1, y1 = min(w, max(x0+1, x1)), min(h, max(y0+1, y1))
    win = np.s_[y0:y1, x0:x1]
    w2, h2 = (x1-x0)*2, (y1-y0)*2
    if alpha is not None:
        a = np.asarray(alpha)[win]
        if a.ndim == 3:
            a = a[..., -1]
        a = a[..., None].astype(np.float32) / (255 if a.dtype == np.uint8 else 1)

    def tile(rgb):
        crop = rgb[win]
        if alpha is not None:
            crop = np.rint(crop*a + np.array([255,0,255])*(1-a)).astype(np.uint8)
        return crop
    over = tile(after).copy()
    for mask, color in ((band, [0,220,255]), (cover | rim, [255,240,0])):
        over[(mask & ~ndimage.binary_erosion(mask, CROSS))[win]] = color
    card = Image.new("RGB", ((w2+4)*4-4, h2+48), (20,20,24))
    words = ImageDraw.Draw(card)
    words.text((6, 5), title, fill="white")
    for j, (rgb, label) in enumerate(zip((tile(src), tile(before), tile(after), over),
                                         ("Source", "Fixed border", "Seam cut", "Cut and search band"))):
        x = j * (w2+4)
        words.text((x+6, 27), label, fill="white")
        card.paste(Image.fromarray(rgb).resize((w2,h2), Image.Resampling.NEAREST), (x,48))
    return card

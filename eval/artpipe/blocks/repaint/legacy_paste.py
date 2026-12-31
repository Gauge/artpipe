"""Main-branch (843470a) element_crop.paste_check, kept only in the bench to compare against the block's
paste_check on real outputs (catch rate and clean false fails). Not used by any tool."""

PASTE_LIMITS = {
    "seam_mean": 8.0,
    "seam_arc": 0.50,
    "boundary_grad_p90": 8.5,
    "backdrop_patch_px": 900,
    "backdrop_patch_share": 0.025,
    "detached_island_px": 900,
    "foreign_share": 0.055,
    "detail_surge": 1.80,
}


def rgb2lab(rgb):
    """sRGB uint8/float [0..255] -> CIELAB (D65, 2-degree observer) in pure NumPy."""
    import numpy as np

    c = np.asarray(rgb, np.float32) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    mat = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float32,
    )
    xyz = (c @ mat.T) / np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    d = 6.0 / 29.0
    f = np.where(xyz > d**3, np.cbrt(np.maximum(xyz, 0.0)), xyz / (3.0 * d * d) + 4.0 / 29.0)
    return np.stack(
        [116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])],
        axis=-1,
    )


def _as_rgb_array(image_or_path, size=None):
    import numpy as np
    from PIL import Image

    if isinstance(image_or_path, np.ndarray):
        arr = image_or_path
        if arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[..., :3]
        return np.asarray(arr, np.uint8)
    if isinstance(image_or_path, Image.Image):
        im = image_or_path.convert("RGB")
        if size and im.size != tuple(size):
            im = im.resize(tuple(size), Image.Resampling.LANCZOS)
        return np.asarray(im, np.uint8)
    with Image.open(image_or_path) as opened:
        im = opened.convert("RGB")
        if size and im.size != tuple(size):
            im = im.resize(tuple(size), Image.Resampling.LANCZOS)
        return np.asarray(im, np.uint8)


def _as_mask_array(mask_or_path, size=None):
    import numpy as np
    from PIL import Image

    if isinstance(mask_or_path, np.ndarray):
        arr = mask_or_path
        if arr.dtype == bool:
            return arr.astype(np.uint8) * 255
        if arr.ndim == 3:
            arr = arr[..., 0]
        return np.asarray(arr, np.uint8)
    if isinstance(mask_or_path, Image.Image):
        im = mask_or_path.convert("L")
        if size and im.size != tuple(size):
            im = im.resize(tuple(size), Image.Resampling.NEAREST)
        return np.asarray(im, np.uint8)
    with Image.open(mask_or_path) as opened:
        im = opened.convert("L")
        if size and im.size != tuple(size):
            im = im.resize(tuple(size), Image.Resampling.NEAREST)
        return np.asarray(im, np.uint8)


def paste_check(after, before, mask, *, feather=6, limits=None):
    """Measured final-pixel paste check catching boundary seams (hard or feathered), pasted backdrop
    holes/patches, detached islands, and miniature figures or foreign content inside a pasted crop."""
    import numpy as np
    from scipy import ndimage as ndi

    lim = {**PASTE_LIMITS, **(limits if isinstance(limits, dict) else {})}
    bef_rgb = _as_rgb_array(before)
    h, w = bef_rgb.shape[:2]
    aft_rgb = _as_rgb_array(after, (w, h))
    mask_u8 = _as_mask_array(mask, (w, h))

    m = mask_u8 > 16
    m_core = mask_u8 > 192
    if not m_core.any():
        m_core = mask_u8 > 127
    if not m.any() or not m_core.any():
        return {
            "ok": True,
            "reasons": [],
            "seam_mean": 0.0,
            "seam_p90": 0.0,
            "seam_arc": 0.0,
            "boundary_grad_mean": 0.0,
            "boundary_grad_p90": 0.0,
            "backdrop_patch_px": 0,
            "backdrop_patch_share": 0.0,
            "detached_island_px": 0,
            "foreign_share": 0.0,
            "detail_surge": 1.0,
        }

    lab_a = rgb2lab(aft_rgb)
    lab_b = rgb2lab(bef_rgb)

    # 1. Contour-normal CIELAB step directly across the paste boundary (spans feathering up to d_in px).
    dist_in = ndi.distance_transform_edt(m).astype(np.float32)
    dist_out = ndi.distance_transform_edt(~m).astype(np.float32)
    gy, gx = np.gradient(ndi.gaussian_filter(dist_in - dist_out, sigma=1.5))
    gnorm = np.hypot(gx, gy) + 1e-6
    nx, ny = gx / gnorm, gy / gnorm

    contour = m & ~ndi.binary_erosion(m, iterations=1)
    contour[:4, :] = contour[-4:, :] = contour[:, :4] = contour[:, -4:] = False
    cy, cx = np.nonzero(contour)

    d_out = 3.0
    d_in = float(max(4, min(14, int(feather) + 3)))
    seam_mean = seam_p90 = seam_arc = 0.0
    if len(cy) >= 16:
        iy = np.clip(np.rint(cy + d_in * ny[cy, cx]).astype(int), 0, h - 1)
        ix = np.clip(np.rint(cx + d_in * nx[cy, cx]).astype(int), 0, w - 1)
        oy = np.clip(np.rint(cy - d_out * ny[cy, cx]).astype(int), 0, h - 1)
        ox = np.clip(np.rint(cx - d_out * nx[cy, cx]).astype(int), 0, w - 1)
        keep = m[iy, ix] & (~m[oy, ox])
        if int(keep.sum()) < 16:
            iy = np.clip(np.rint(cy + 2.0 * ny[cy, cx]).astype(int), 0, h - 1)
            ix = np.clip(np.rint(cx + 2.0 * nx[cy, cx]).astype(int), 0, w - 1)
            keep = m[iy, ix] & (~m[oy, ox])
        if int(keep.sum()) >= 12:
            iy, ix, oy, ox = iy[keep], ix[keep], oy[keep], ox[keep]
            step_b = np.linalg.norm(lab_b[iy, ix] - lab_b[oy, ox], axis=-1)
            step_a = np.linalg.norm(lab_a[iy, ix] - lab_a[oy, ox], axis=-1)
            ex = np.maximum(0.0, step_a - step_b)
            seam_mean = float(ex.mean())
            seam_p90 = float(np.percentile(ex, 90))
            smooth_b = step_b < 8.0
            if int(smooth_b.sum()) >= 12:
                seam_arc = float((ex[smooth_b] > 10.0).mean())
            else:
                seam_arc = float((ex > 12.0).mean())

    # 2. Multi-span (4 px) boundary gradient excess for sharp or softly blurred cut lines.
    def _grad_span(lab, span):
        g = np.zeros(lab.shape[:2], dtype=np.float32)
        if lab.shape[1] > span:
            gx_s = np.linalg.norm(lab[:, span:] - lab[:, :-span], axis=-1)
            g[:, span // 2 : span // 2 + gx_s.shape[1]] += gx_s
        if lab.shape[0] > span:
            gy_s = np.linalg.norm(lab[span:, :] - lab[:-span, :], axis=-1)
            g[span // 2 : span // 2 + gy_s.shape[0], :] += gy_s
        return g * 0.5

    span = min(4, max(1, min(h, w) // 8))
    g4_a = _grad_span(lab_a, span)
    g4_b = _grad_span(lab_b, span)
    bnd = ndi.binary_dilation(m, iterations=3) & ~ndi.binary_erosion(m, iterations=max(4, int(feather) + 2))
    bnd_grad_mean = float((g4_a[bnd] - g4_b[bnd]).mean()) if bnd.any() else 0.0
    bnd_grad_p90 = float(np.percentile(np.maximum(0.0, g4_a[bnd] - g4_b[bnd]), 90)) if bnd.any() else 0.0

    # 3. Backdrop holes/patches inside interior foreground + newly detached islands.
    def _local_grad1(lab):
        gx1 = np.zeros(lab.shape[:2], dtype=np.float32)
        gy1 = np.zeros(lab.shape[:2], dtype=np.float32)
        if lab.shape[1] > 1:
            gx1[:, 1:] = np.linalg.norm(lab[:, 1:] - lab[:, :-1], axis=-1)
        if lab.shape[0] > 1:
            gy1[1:, :] = np.linalg.norm(lab[1:, :] - lab[:-1, :], axis=-1)
        return np.maximum(gx1, gy1)

    g1_a = _local_grad1(lab_a)
    g1_b = _local_grad1(lab_b)
    bw = min(6, max(1, min(h, w) // 8))
    border = np.concatenate(
        [
            lab_b[:bw].reshape(-1, 3),
            lab_b[-bw:].reshape(-1, 3),
            lab_b[:, :bw].reshape(-1, 3),
            lab_b[:, -bw:].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_med = np.median(border, axis=0)
    has_flat_bg = float(np.percentile(np.linalg.norm(border - bg_med, axis=-1), 75)) < 5.0

    backdrop_patch_px = 0
    backdrop_patch_share = 0.0
    detached_island_px = 0
    is_bg_b = np.zeros((h, w), dtype=bool)
    if has_flat_bg:
        flat_a = ndi.maximum_filter(g1_a, size=3) < 2.0
        flat_b = ndi.maximum_filter(g1_b, size=3) < 2.0
        is_bg_a = (np.linalg.norm(lab_a - bg_med, axis=-1) < 4.5) & flat_a
        is_bg_b = (np.linalg.norm(lab_b - bg_med, axis=-1) < 4.5) & flat_b
        fg_b = ~is_bg_b
        ero = min(8, max(1, min(h, w) // 16))
        deep_fg_b = ndi.binary_erosion(fg_b, iterations=ero) & m_core
        new_bg = is_bg_a & deep_fg_b
        min_patch = min(64, max(8, int(m_core.sum()) // 16))
        lbl, n = ndi.label(new_bg)
        if n > 0:
            sz = np.bincount(lbl.ravel())
            sz[0] = 0
            big = np.isin(lbl, np.nonzero(sz >= min_patch)[0])
            backdrop_patch_px = int(big.sum())
            if int(deep_fg_b.sum()) >= min_patch:
                backdrop_patch_share = float(backdrop_patch_px / int(deep_fg_b.sum()))

        fg_s_b = ndi.binary_opening(np.linalg.norm(lab_b - bg_med, axis=-1) > 6.0, iterations=1)
        fg_s_a = ndi.binary_opening(np.linalg.norm(lab_a - bg_med, axis=-1) > 6.0, iterations=1)
        lbl_a, na = ndi.label(fg_s_a)
        if na > 1:
            sa = np.bincount(lbl_a.ravel())
            sa[0] = 0
            det_a = (lbl_a > 0) & (lbl_a != int(np.argmax(sa)))
            lbl_b, nb = ndi.label(fg_s_b)
            if nb > 1:
                sb = np.bincount(lbl_b.ravel())
                sb[0] = 0
                det_b = (lbl_b > 0) & (lbl_b != int(np.argmax(sb)))
            else:
                det_b = np.zeros_like(fg_s_b)
            detached_island_px = int((det_a & ~det_b & ndi.binary_dilation(m, iterations=2)).sum())

    # 4. Miniature figure / foreign content inside the mask (foreign palette + internal fine-edge surge).
    ctx = ndi.binary_dilation(m, iterations=32) & ~m
    ref_pool = lab_b[m | ctx]
    changed = m_core & (np.linalg.norm(lab_a - lab_b, axis=-1) > 6.0)
    foreign_share = 0.0
    if len(ref_pool) > 0 and int(changed.sum()) >= 16:
        rng = np.random.default_rng(0)
        sample = ref_pool[rng.choice(len(ref_pool), size=min(1200, len(ref_pool)), replace=False)]
        pts = lab_a[changed]
        from scipy.spatial import cKDTree

        dmin = cKDTree(sample).query(pts, k=1)[0].astype(np.float32)  # exact; same values as brute force
        foreign_share = float((dmin > 14.0).sum() / max(1, int(m_core.sum())))

    inner = ndi.binary_erosion(m_core, iterations=4)
    if int(inner.sum()) < 32:
        inner = m_core
    edge_in_a = float((g1_a[inner] > 6.0).mean())
    edge_in_b = float((g1_b[inner] > 6.0).mean())
    ctx_fg = ctx & (~is_bg_b if has_flat_bg else ctx)
    edge_ctx = float((g1_b[ctx_fg] > 6.0).mean()) if int(ctx_fg.sum()) >= 32 else edge_in_b
    detail_surge = edge_in_a / max(0.04, max(edge_in_b, edge_ctx))

    reasons = []
    if seam_mean > lim["seam_mean"]:
        reasons.append(f"seam_mean {seam_mean:.2f} > {lim['seam_mean']}")
    if seam_arc > lim["seam_arc"]:
        reasons.append(f"seam_arc {seam_arc:.3f} > {lim['seam_arc']}")
    if bnd_grad_p90 > lim["boundary_grad_p90"]:
        reasons.append(f"boundary_grad_p90 {bnd_grad_p90:.2f} > {lim['boundary_grad_p90']}")
    if backdrop_patch_px > lim["backdrop_patch_px"] or backdrop_patch_share > lim["backdrop_patch_share"]:
        reasons.append(
            f"backdrop_patch {backdrop_patch_px}px ({backdrop_patch_share:.3f}) > {lim['backdrop_patch_px']}px/{lim['backdrop_patch_share']}"
        )
    if detached_island_px > lim["detached_island_px"]:
        reasons.append(f"detached_island_px {detached_island_px} > {lim['detached_island_px']}")
    if foreign_share > lim["foreign_share"]:
        reasons.append(f"foreign_share {foreign_share:.3f} > {lim['foreign_share']}")
    if detail_surge > lim["detail_surge"]:
        reasons.append(f"detail_surge {detail_surge:.2f} > {lim['detail_surge']}")

    return {
        "ok": not reasons,
        "reasons": reasons,
        "seam_mean": round(seam_mean, 2),
        "seam_p90": round(seam_p90, 2),
        "seam_arc": round(seam_arc, 3),
        "boundary_grad_mean": round(bnd_grad_mean, 2),
        "boundary_grad_p90": round(bnd_grad_p90, 2),
        "backdrop_patch_px": backdrop_patch_px,
        "backdrop_patch_share": round(backdrop_patch_share, 3),
        "detached_island_px": detached_island_px,
        "foreign_share": round(foreign_share, 3),
        "detail_surge": round(detail_surge, 2),
    }

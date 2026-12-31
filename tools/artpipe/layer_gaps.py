"""Open interior gaps and refine outer edges with continuous soft opacity.

Entry points:
    exact(rgb, rows, owner, depth, *, only=None, way="auto", compare=False, ...)
        -> (new_owner, alphas, facts)
    blend_place_alphas(base_alpha, candidates, *, neighbours=None, goes_too=None, places=None)
        -> (merged_alpha, applied)
    snap_alpha_to_pixel_grid(alpha, rgb, *, pixel_art=None) -> (alpha, grid_info)
    join_behind_picture(source_rgb, draft_rgb, cover_full, seen_mask)
        -> (joined_rgb, matched_draft, sw_u8, join_facts)
    render_ways_sheet(rgb, rgba_cutout, rgba_one_draft, out_path, *, label="thing") -> Path

Two ways:
- Way A (`cutout` / `"A"`, unwatched default): shared `cutout.dual_matte` (`feynobg` + `pixelmatte`
  when total RAM >= 16 GiB, else `feynobg` + `birefnet_matting`, with 2x-3x zoomed second looks).
- Way C (`one_draft` / `"C"`, caller choice): ONE Klein edit onto a single maximally contrasting
  plain ground -> Lab keying -> `draft_join.align_thing` -> source RGB unmixed via `layer_cleanup`.

Numeric guards are notes only: they refuse nothing and never return a solid rectangle.
Pure stdlib at import time so CLI discovery and `./art check` load no ML packages.
"""

from __future__ import annotations

import inspect
from pathlib import Path
import tempfile

AGREE_TOL = 0.22
SECOND_LOOK_SCALE_MIN = 2.0
SECOND_LOOK_SCALE_MAX = 3.0
SECOND_LOOK_TARGET_PX = 640
SECOND_LOOK_MAX_SIDE = 1280
SECOND_LOOK_MAX_REGIONS = 4


def total_ram_gib() -> float:
    """Delegate machine total main RAM check to shared `cutout.total_ram_gib`."""
    import cutout

    return float(cutout.total_ram_gib())


def select_engines(*, total_ram_gib: float | None = None, free_ram_gib: float | None = None) -> dict:
    """Delegate dual matting engine selection to shared `cutout.select_dual_engines`."""
    import cutout

    ram = total_ram_gib if total_ram_gib is not None else free_ram_gib
    return cutout.select_dual_engines(total_ram_gib_val=ram)


def _to_lab(rgb):
    import cv2 as cv
    import numpy as np

    u8 = np.asarray(rgb, np.uint8)[..., :3]
    lab = cv.cvtColor(u8, cv.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1] -= 128.0
    lab[..., 2] -= 128.0
    return lab


def _repair_border_flaps(*_args, **_kwargs):
    """Kept as a no-op stub for finder compatibility tests (`test_layer_own`)."""
    return None


def _detect_clipped_sides(mask) -> list[str]:
    """Detect interior sides where `mask` ends in a straight line (box-cut finder border)."""
    import numpy as np

    m = np.asarray(mask, dtype=bool)
    h, w = m.shape
    ys, xs = np.nonzero(m)
    if ys.size < 64:
        return []
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    bh, bw = max(1, y1 - y0 + 1), max(1, x1 - x0 + 1)
    clipped = []
    if x0 >= 4 and int(m[y0 : y1 + 1, x0 : min(w, x0 + 2)].any(axis=1).sum()) >= 0.35 * bh:
        clipped.append("left")
    if x1 <= w - 5 and int(m[y0 : y1 + 1, max(0, x1 - 1) : x1 + 1].any(axis=1).sum()) >= 0.35 * bh:
        clipped.append("right")
    if y0 >= 4 and int(m[y0 : min(h, y0 + 2), x0 : x1 + 1].any(axis=0).sum()) >= 0.35 * bw:
        clipped.append("top")
    if y1 <= h - 5 and int(m[max(0, y1 - 1) : y1 + 1, x0 : x1 + 1].any(axis=0).sum()) >= 0.35 * bw:
        clipped.append("bottom")
    if len(clipped) == 4 and float(m[y0 : y1 + 1, x0 : x1 + 1].mean()) >= 0.96:
        return []
    return clipped


def _expand_clipped_scope(mask, clipped_sides: list[str], front_mask):
    """Expand search scope outward beyond straight-cut interior sides without crossing front occluders."""
    import numpy as np

    m = np.asarray(mask, dtype=bool)
    h, w = m.shape
    if not clipped_sides or not m.any():
        return m.copy()
    ys, xs = np.nonzero(m)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    ex = max(24, int(round(0.28 * (x1 - x0))))
    ey = max(24, int(round(0.28 * (y1 - y0))))
    nx0 = max(0, x0 - ex) if "left" in clipped_sides else x0
    nx1 = min(w, x1 + ex) if "right" in clipped_sides else x1
    ny0 = max(0, y0 - ey) if "top" in clipped_sides else y0
    ny1 = min(h, y1 + ey) if "bottom" in clipped_sides else y1
    expanded = m.copy()
    expanded[ny0:ny1, nx0:nx1] = True
    if front_mask is not None:
        expanded &= ~np.asarray(front_mask, dtype=bool)
    return expanded | m


def _crop_box(mask, pad_frac: float = 0.14, min_pad: int = 24) -> tuple[int, int, int, int]:
    import numpy as np

    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return 0, 0, w, h
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    pad = max(min_pad, int(round(max(y1 - y0, x1 - x0) * pad_frac)))
    return max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)


def _row_name(rows, idx: int) -> str:
    r = rows[idx]
    return str(r.get("name") or r.get("id") or f"row_{idx}")


def _is_scene_role(row: dict) -> bool:
    return str(row.get("role") or "").lower() in ("scene", "background")


def _row_depth(rows, idx: int, depth=None, mask=None) -> float:
    import numpy as np

    r = rows[idx]
    if r.get("z") is not None:
        return float(r["z"])
    if isinstance(r.get("depth"), (int, float)):
        return float(r["depth"])
    if isinstance(r.get("depth"), (list, tuple)) and r["depth"]:
        return float(np.mean(r["depth"]))
    if depth is not None and mask is not None and mask.any():
        return float(np.median(depth[mask]))
    return 0.0 if _is_scene_role(r) else 0.5


def _isolate_request(row: dict, idx: int, isolate) -> tuple[bool, str | None]:
    """Return `(requested, label)` only when the caller explicitly names a garment/part to isolate."""
    for key in ("isolate_subject", "garment", "on_plain_ground"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return True, val.strip()
        if val is True:
            return True, str(row.get("name") or row.get("id") or f"row_{idx}")
    if isinstance(isolate, dict):
        for k in (idx, row.get("name"), row.get("id")):
            if k in isolate and isolate[k]:
                v = isolate[k]
                return True, (v.strip() if isinstance(v, str) and v.strip() else str(row.get("name") or k))
    elif isinstance(isolate, (set, list, tuple)):
        if any(k in isolate for k in (idx, row.get("name"), row.get("id"))):
            return True, str(row.get("name") or row.get("id") or f"row_{idx}")
    elif isolate is True:
        return True, str(row.get("name") or row.get("id") or f"row_{idx}")
    return False, None


def _front_occluder_mask(rows, owner, my_idx: int, depth=None):
    """Mask of pixels owned by strictly nearer non-scene objects (never opened by a behind object)."""
    import numpy as np

    h, w = owner.shape
    my_z = rows[my_idx].get("z")
    my_d = _row_depth(rows, my_idx, depth, owner == my_idx)
    front = np.zeros((h, w), dtype=bool)
    for j in np.unique(owner):
        j = int(j)
        if j < 0 or j == my_idx or _is_scene_role(rows[j]):
            continue
        jz = rows[j].get("z")
        if my_z is not None and jz is not None:
            if float(jz) > float(my_z):
                front |= (owner == j)
        elif _row_depth(rows, j, depth, owner == j) > my_d + 0.03:
            front |= (owner == j)
    return front


def _reassign_gaps(rgb_c, rows, own_c, my_idx: int, opened_c, depth_c=None):
    """Assign opened pixels to the nearest valid layer behind `my_idx` (never leaving -1 unowned)."""
    import numpy as np
    from scipy import ndimage

    new_own = own_c.copy()
    given_to: dict[str, int] = {}
    if not opened_c.any():
        return new_own, given_to
    my_z = rows[my_idx].get("z")
    my_d = _row_depth(rows, my_idx, depth_c, own_c == my_idx)
    valid = []
    for j in np.unique(own_c):
        j = int(j)
        if j < 0 or j == my_idx:
            continue
        jz = rows[j].get("z")
        if _is_scene_role(rows[j]):
            valid.append(j)
        elif my_z is not None and jz is not None and float(jz) < float(my_z):
            valid.append(j)
        elif my_z is None and _row_depth(rows, j, depth_c, own_c == j) <= my_d + 0.02:
            valid.append(j)
    if not valid:
        fallback = next((i for i, r in enumerate(rows) if i != my_idx and _is_scene_role(r)), 0 if my_idx != 0 else -1)
        if fallback >= 0:
            new_own[opened_c] = fallback
            given_to[_row_name(rows, fallback)] = int(opened_c.sum())
        return new_own, given_to
    valid_mask = np.isin(own_c, valid)
    _, idx_near = ndimage.distance_transform_edt(~valid_mask, return_indices=True)
    assigned = own_c[idx_near[0][opened_c], idx_near[1][opened_c]]
    new_own[opened_c] = assigned
    for j in np.unique(assigned):
        given_to[_row_name(rows, int(j))] = int((assigned == j).sum())
    return new_own, given_to


def _adapt_runner(runner, *, label: str, first_pass_name: str = "first"):
    """Adapt single-crop runner `(crop, engines=..., label=..., pass_name=...)` to `cutout.dual_matte`."""
    if runner is None:
        return None
    sig = inspect.signature(runner)
    if "band" in sig.parameters:
        return runner

    def _batch(crops, *, engines, band=None, pass_name="first"):
        a1s, a2s = [], []
        p_name = first_pass_name if pass_name == "first" else pass_name
        for crop in crops:
            m1, m2 = runner(crop, engines=engines, label=label, pass_name=p_name)
            a1s.append(m1)
            a2s.append(m2)
        return a1s, a2s

    return _batch


def _model_dropped_subject(alpha, mask_crop) -> dict:
    """Diagnostic note only: checks whether a matte dropped large contiguous parts of `mask_crop`."""
    import cv2 as cv
    import numpy as np

    m = np.asarray(mask_crop, dtype=bool)
    area = int(m.sum())
    if area < 64:
        return {"dropped": False, "kept_frac": 1.0, "largest_cc_frac": 0.0, "bdr_erased_frac": 0.0, "span_frac": [1.0, 1.0], "reason": "small"}
    kept = m & (alpha >= 0.5)
    erased = m & (~kept)
    kept_frac = float(kept.sum()) / float(area)
    n_cc, cc_lab, stats, _ = cv.connectedComponentsWithStats(erased.astype(np.uint8), connectivity=8)
    largest_cc_frac = 0.0
    largest_cid = 0
    for cid in range(1, n_cc):
        frac = float(stats[cid, cv.CC_STAT_AREA]) / float(area)
        if frac > largest_cc_frac:
            largest_cc_frac, largest_cid = frac, cid
    m_u8 = m.astype(np.uint8)
    outer_bdr = m & (~(cv.erode(m_u8, cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))) > 0))
    bdr_erased_frac = (
        float(((cc_lab == largest_cid) & outer_bdr).sum()) / float(outer_bdr.sum())
        if largest_cid > 0 and outer_bdr.any()
        else 0.0
    )
    mys, mxs = np.nonzero(m)
    kys, kxs = np.nonzero(kept)
    kw_frac = float(int(kxs.max() - kxs.min() + 1)) / max(1, int(mxs.max() - mxs.min() + 1)) if kxs.size else 0.0
    kh_frac = float(int(kys.max() - kys.min() + 1)) / max(1, int(mys.max() - mys.min() + 1)) if kys.size else 0.0
    is_dropped, reason = False, "ok"
    if largest_cc_frac >= 0.35 and bdr_erased_frac >= 0.25:
        is_dropped, reason = True, "large_contiguous_drop"
    elif kept_frac < 0.65 and (kw_frac < 0.55 or kh_frac < 0.55):
        is_dropped, reason = True, "spatial_span_collapse"
    return {
        "dropped": is_dropped,
        "kept_frac": round(kept_frac, 4),
        "largest_cc_frac": round(largest_cc_frac, 4),
        "bdr_erased_frac": round(bdr_erased_frac, 4),
        "span_frac": [round(kw_frac, 3), round(kh_frac, 3)],
        "reason": reason,
    }


def pick_one_draft_ground(rgb_crop, mask_crop, *, ground: str | None = None) -> tuple[str, str, tuple[int, int, int]]:
    """Choose ONE maximally contrasting flat ground for Way C (single-draft isolation).

    Measures foreground-distinct pixels (excluding outer-ring backdrop tone so contrasting cloth seen
    through lace holes does not skew the thing's tone):
    - dark things (`p80(L) < 55`) -> pure white (#FFFFFF)
    - light things (`p20(L) > 52`) -> jet-black (#000000)
    - mixed dark+light things -> strongest contrasting vivid chroma ground (magenta/green/cyan).
    """
    import cv2 as cv
    import numpy as np

    named = {
        "white": ("white", "pure white (#FFFFFF)", (255, 255, 255)),
        "black": ("black", "jet-black (#000000)", (0, 0, 0)),
        "magenta": ("magenta", "bright flat magenta (#FF00E6)", (255, 0, 230)),
        "green": ("green", "bright flat chroma green (#00E63C)", (0, 230, 60)),
        "cyan": ("cyan", "bright flat cyan (#00D7FF)", (0, 215, 255)),
    }
    if ground is not None:
        g = str(ground).strip().lower()
        if g in named:
            return named[g]
        raise ValueError(f"Unknown plain ground {ground!r}; expected one of {sorted(named)}")
    m = np.asarray(mask_crop, dtype=bool)
    if not m.any():
        return named["white"]
    lab = _to_lab(rgb_crop)
    ring = (cv.dilate(m.astype(np.uint8), cv.getStructuringElement(cv.MORPH_ELLIPSE, (25, 25))) > 0) & (~m)
    lab_fg = lab[m]
    if int(ring.sum()) >= 32:
        ring_med = np.median(lab[ring], axis=0)
        distinct = np.linalg.norm(lab_fg - ring_med[None, :], axis=-1) > 16.0
        if int(distinct.sum()) >= max(32, int(0.08 * len(lab_fg))):
            lab_fg = lab_fg[distinct]
    lum = lab_fg[:, 0]
    if float(np.percentile(lum, 80)) < 55.0:
        return named["white"]
    if float(np.percentile(lum, 20)) > 52.0:
        return named["black"]
    sample = lab_fg[:: max(1, len(lab_fg) // 512)]
    best, best_score = named["magenta"], -1.0
    for key in ("magenta", "green", "cyan"):
        c_lab = _to_lab(np.full((1, 1, 3), named[key][2], dtype=np.uint8))[0, 0]
        score = float(np.percentile(np.linalg.norm(sample - c_lab[None, :], axis=-1), 10))
        if score > best_score:
            best_score, best = score, named[key]
    return best


def key_plain_ground(draft_rgb, ground_rgb=None, *, mask_hint=None):
    """Extract continuous soft opacity (float32 0..1) from ONE plain-ground draft by Lab keying."""
    import numpy as np

    rgb = np.asarray(draft_rgb, dtype=np.uint8)[..., :3]
    h, w = rgb.shape[:2]
    lab = _to_lab(rgb)
    if ground_rgb is not None:
        g_lab = _to_lab(np.full((1, 1, 3), ground_rgb, dtype=np.uint8))[0, 0]
        clean = np.linalg.norm(lab - g_lab[None, None, :], axis=-1) <= 12.0
        bg_lab = np.median(lab[clean], axis=0) if int(clean.sum()) >= 64 else g_lab
    else:
        b = max(4, min(24, min(h, w) // 25))
        bmask = np.zeros((h, w), dtype=bool)
        bmask[:b, :] = bmask[-b:, :] = bmask[:, :b] = bmask[:, -b:] = True
        bg_lab = np.median(lab[bmask], axis=0)

    d_lab = np.linalg.norm(lab - bg_lab[None, None, :], axis=-1)
    is_achromatic = float(np.hypot(bg_lab[1], bg_lab[2])) < 8.0 and (bg_lab[0] < 12.0 or bg_lab[0] > 88.0)
    fg_cand = d_lab > 24.0
    if mask_hint is not None:
        mh = np.asarray(mask_hint, dtype=bool)
        if mh.shape == (h, w) and (fg_cand & mh).sum() >= 64:
            fg_cand = fg_cand & mh
    fg_dist = float(np.percentile(d_lab[fg_cand], 65)) if int(fg_cand.sum()) >= 64 else 65.0
    if is_achromatic:
        d_lo = float(np.clip(0.14 * fg_dist, 5.0, 16.0))
        d_hi = float(np.clip(0.40 * fg_dist, 22.0, 42.0))
    else:
        d_lo, d_hi = 10.0, 30.0
    return np.clip((d_lab - d_lo) / max(1.0, d_hi - d_lo), 0.0, 1.0).astype(np.float32)


def snap_alpha_to_pixel_grid(alpha, rgb, *, pixel_art=None):
    """Whole cells of pixel art, taken or left by majority, by the one measure of the picture (`pixel_layers`).

    Returns `(alpha_f32, grid_info_or_None)`. Non-pixel-art inputs are returned unchanged.
    """
    import numpy as np
    import pixel_layers

    a = np.clip(np.asarray(alpha, dtype=np.float32), 0.0, 1.0)
    info = pixel_layers.measured(rgb, pixel_art)
    if info is None:
        return a, None
    snapped = pixel_layers.Cells(info, a.shape).most(a).astype(np.float32)
    return snapped, {"grid_size": int(info["grid_size"]), "grid_offset": list(info.get("grid_offset") or (0, 0)), **({"cell": info["cell"]} if info.get("cell") else {}),
                     "exact_grid": bool(info.get("exact_grid"))}


def _normalize_way(way: str | None) -> str:
    if way is None:
        return "auto"
    key = str(way).strip().lower()
    aliases = {"auto": "auto", "a": "cutout", "cutout": "cutout", "c": "one_draft", "one_draft": "one_draft", "one": "one_draft", "plain": "one_draft"}
    if key not in aliases:
        raise ValueError(f"Unknown way {way!r}; expected 'auto', 'cutout'/'A', or 'one_draft'/'C'")
    return aliases[key]


def _load_region_mask(entry, shape_hw: tuple[int, int]):
    import numpy as np
    from PIL import Image

    h, w = shape_hw
    if isinstance(entry, (list, tuple)) and len(entry) == 4 and all(isinstance(v, (int, float)) for v in entry):
        x0, y0, x1, y1 = (int(round(v)) for v in entry)
        x0, x1 = max(0, min(w, x0)), max(0, min(w, x1))
        y0, y1 = max(0, min(h, y0)), max(0, min(h, y1))
        m = np.zeros((h, w), dtype=bool)
        if x1 > x0 and y1 > y0:
            m[y0:y1, x0:x1] = True
        return m
    if isinstance(entry, (str, Path)):
        p = Path(entry)
        if not p.is_file():
            raise ValueError(f"Region mask file not found: {entry}")
        with Image.open(p) as im:
            arr = np.asarray(im.convert("L"), dtype=np.uint8)
        if arr.shape != (h, w):
            import cv2 as cv

            arr = cv.resize(arr, (w, h), interpolation=cv.INTER_NEAREST)
        return arr > 127
    arr = np.asarray(entry)
    if arr.shape[:2] != (h, w):
        raise ValueError(f"Region mask shape {arr.shape[:2]} does not match canvas {(h, w)}")
    return (arr[..., 0] if arr.ndim == 3 else arr) > 0.5


def blend_place_alphas(
    base_alpha,
    candidates: dict[str, object],
    *,
    neighbours=None,
    goes_too=None,
    places=None,
    default_feather: int = 16,
):
    """Merge a base candidate alpha with per-place overrides (`neighbours`, `goes_too`, `places`)
    using smooth cosine-feathered boundary weights so no hard step appears at any place border."""
    import numpy as np
    from scipy import ndimage

    out = np.clip(np.asarray(base_alpha, dtype=np.float32).copy(), 0.0, 1.0)
    h, w = out.shape[:2]
    cand_map: dict[str, np.ndarray] = {}
    short_map = {"cutout": "A", "one_draft": "C"}
    for k, v in (candidates or {}).items():
        if v is None:
            continue
        arr = np.clip(np.asarray(v, dtype=np.float32), 0.0, 1.0)
        if arr.shape == (h, w):
            cand_map[k] = arr
            if k.lower() in ("a", "c", "cutout", "one_draft", "one", "plain"):
                lk = _normalize_way(k)
                cand_map[lk] = arr
                if lk in short_map:
                    cand_map[short_map[lk]] = arr

    def _feather_weight(reg_bool, feather_px: int):
        if not reg_bool.any():
            return np.zeros((h, w), dtype=np.float32)
        ys, xs = np.nonzero(reg_bool)
        fpx = max(1, min(int(feather_px), max(2, min(int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)) // 3)))
        t = np.clip(ndimage.distance_transform_edt(reg_bool).astype(np.float32) / float(fpx), 0.0, 1.0)
        return (0.5 - 0.5 * np.cos(np.pi * t)).astype(np.float32)

    def _as_list(val):
        if val is None:
            return []
        if isinstance(val, (dict, str, Path)):
            return [val]
        if isinstance(val, (list, tuple)) and len(val) == 4 and all(isinstance(v, (int, float)) for v in val):
            return [list(val)]
        return list(val)

    def _resolve_target(w_name):
        w_low = str(w_name).strip().lower()
        if w_low == "keep":
            return np.ones((h, w), dtype=np.float32)
        if w_low in ("open", "drop", "remove", "goes_too"):
            return np.zeros((h, w), dtype=np.float32)
        norm = _normalize_way(w_low)
        if norm not in cand_map:
            raise ValueError(f"Candidate way {w_name!r} is not available in candidates {sorted(cand_map)}")
        return cand_map[norm]

    applied = []
    for kind, items, default_way in (("neighbours", neighbours, "keep"), ("place", places, "keep"), ("goes_too", goes_too, "open")):
        for item in _as_list(items):
            if isinstance(item, dict):
                src_reg = item.get("mask") if "mask" in item else item.get("box")
                if src_reg is None:
                    continue
                reg = _load_region_mask(src_reg, (h, w))
                fpx = int(item.get("feather", default_feather))
                w_name = "open" if kind == "goes_too" else item.get("way", item.get("choice", default_way))
            else:
                if kind == "place":
                    continue
                reg = _load_region_mask(item, (h, w))
                fpx = default_feather
                w_name = default_way
            wt = _feather_weight(reg, fpx)
            out = out * (1.0 - wt) + _resolve_target(w_name) * wt
            applied.append({"kind": kind, "way": w_name, "pixels": int(reg.sum())})
    return np.clip(out, 0.0, 1.0).astype(np.float32), applied


def _run_one_draft_edit(
    rgb_crop,
    mask_crop,
    label: str,
    *,
    is_garment: bool = False,
    ground: str | None = None,
    one_draft_runner=None,
    plain_runner=None,
    seed: int = 31,
    priority: int = 2,
):
    """Isolate `label` onto ONE maximally contrasting flat ground by a single Klein edit."""
    import cv2 as cv
    import numpy as np
    from PIL import Image

    g_key, g_prompt, g_rgb = pick_one_draft_ground(rgb_crop, mask_crop, ground=ground)
    h, w = rgb_crop.shape[:2]
    if one_draft_runner is not None:
        out = one_draft_runner(rgb_crop, mask_crop, label=label, is_garment=is_garment, ground_key=g_key, ground_rgb=g_rgb)
    elif plain_runner is not None:
        out = plain_runner(rgb_crop, mask_crop, label=label, bg_name=g_prompt, bg_rgb=g_rgb)
    else:
        import layer_fill_shared
        import paths as art_paths

        if is_garment:
            prompt = (
                f"Keep ONLY the {label} in the exact same position, scale, full span, folds, and every "
                f"lace, mesh, or netting opening unchanged against a completely uniform pure flat {g_prompt} "
                f"background. Remove the person, skin, hair, all underlying clothing, and the entire "
                f"background completely so {g_prompt} shows cleanly through every single hole."
            )
        else:
            prompt = (
                f"Keep ONLY the {label} in the exact same position, scale, full span, and every bar, spoke, "
                f"wire, spindle, scroll, and thin detail unchanged against a completely uniform pure flat {g_prompt} "
                f"background. Remove all leaves, foliage, walls, shadows, and background scenery completely "
                f"so {g_prompt} shows cleanly through every single opening."
            )
        root = Path(art_paths.code_root) / "data/artpipe/tmp/layer_gaps_one_draft"
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="one_draft_", dir=str(root)) as tmp:
            in_p = Path(tmp) / "crop.png"
            Image.fromarray(np.asarray(rgb_crop, np.uint8)).save(in_p)
            step = {
                "id": f"one_draft_{g_key}",
                "kind": "edit",
                "engine": "klein",
                "input": str(in_p),
                "prompt": prompt,
                "seed": int(seed),
                "steps": 4,
                "sampler": "euler",
                "scheduler": "flux2",
            }
            reports, dirs = layer_fill_shared._default_runner([step], int(seed), priority=priority)
            d = Path(dirs.get(step["id"], "/nonexistent"))
            png = d / "pass-01.png" if (d / "pass-01.png").is_file() else d / "retouched.png"
            if reports.get(step["id"], {}).get("state") != "ok" or not png.is_file():
                return None
            with Image.open(png) as im:
                out = np.asarray(im.convert("RGB"), dtype=np.uint8)
    if out is None:
        return None
    arr = np.asarray(out, dtype=np.uint8)[..., :3]
    if arr.shape[:2] != (h, w):
        arr = cv.resize(arr, (w, h), interpolation=cv.INTER_LINEAR)
    return arr, g_key, g_rgb


def _bridge_behind_mask(orig_mask, cover_full, *, behind_finder_mask=None):
    """Build a continuous whole-thing guide mask across visible parts and behind-cover regions."""
    import cv2 as cv
    import numpy as np

    m = np.asarray(orig_mask, dtype=bool)
    cov = np.asarray(cover_full, dtype=bool)
    if behind_finder_mask is not None:
        bf = np.asarray(behind_finder_mask, dtype=bool)
        if bf.shape == m.shape and bf.any():
            return m | bf
    if not m.any() or not cov.any():
        return m.copy()
    ys, xs = np.nonzero(m)
    hull = cv.convexHull(np.stack([xs, ys], axis=1).astype(np.int32))
    hull_u8 = np.zeros(m.shape, dtype=np.uint8)
    cv.fillConvexPoly(hull_u8, hull, 1)
    pad = max(12, min(48, int(round(0.04 * min(int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1))))))
    ker = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
    return m | ((cv.dilate(hull_u8, ker) > 0) & cov)


def join_behind_picture(source_rgb, draft_rgb, cover_full, seen_mask, *, pixel_art: bool | None = None):
    """Align `draft_rgb` to `source_rgb` on visible lines (`draft_join.align_thing`), then join
    visible pixels from `source_rgb` with behind-cover pixels from `draft_rgb` via `draft_join.join`."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage
    import draft_join

    h, w = source_rgb.shape[:2]
    cov = np.asarray(cover_full, dtype=bool)
    seen = np.asarray(seen_mask, dtype=bool)
    aligned_draft, align_facts = draft_join.align_thing(
        source_rgb, draft_rgb, mask=seen, exclude=cov, ground=False, pixel_art=pixel_art,
    )
    dist = ndimage.distance_transform_edt(~cov)
    protect = seen & (dist >= max(12, int(round(0.03 * min(h, w)))))
    j_pil, m_pil, sw_pil, join_facts = draft_join.join(
        Image.fromarray(source_rgb, "RGB"),
        Image.fromarray(aligned_draft, "RGB"),
        exclude=cov,
        protect=protect if int(protect.sum()) >= 24 else None,
        pixel_art=pixel_art,
    )
    join_facts["thing_align"] = align_facts
    return (
        np.asarray(j_pil.convert("RGB"), dtype=np.uint8).copy(),
        np.asarray(m_pil.convert("RGB"), dtype=np.uint8).copy(),
        np.asarray(sw_pil.convert("L"), dtype=np.uint8).copy(),
        join_facts,
    )


def _solve_dual_matte(
    rgb_crop,
    mask_crop,
    front_crop,
    crop_box: tuple[int, int, int, int],
    *,
    label: str,
    engines: dict,
    runner=None,
    priority: int = 2,
    matte_rgb_crop=None,
    plain_runner=None,
    one_draft_runner=None,
    ground: str | None = None,
    way: str = "auto",
    compare: bool = False,
    seed: int = 31,
    isolate_requested: bool = False,
    isolate_label: str | None = None,
    keep_under_front: bool = False,
    expanded_scope_crop=None,
    pixel_art: bool | None = None,
):
    """Continuous soft opacity from Way A (`cutout.dual_matte`) and Way C (ONE plain-ground draft
    -> Lab keying -> `draft_join.align_thing`). Numeric checks are notes only."""
    import cv2 as cv
    import numpy as np
    import cutout
    import draft_join

    way_norm = _normalize_way(way)
    ch, cw = mask_crop.shape
    cx0, cy0, _, _ = crop_box
    ys, xs = np.nonzero(mask_crop)
    bh = int(ys.max() - ys.min() + 1) if ys.size else ch
    bw = int(xs.max() - xs.min() + 1) if xs.size else cw
    margin = max(3, min(10, int(round(0.015 * min(bh, bw)))))
    ker_m = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
    eff_front = np.zeros_like(front_crop, dtype=bool) if keep_under_front else front_crop
    base_scope = mask_crop if expanded_scope_crop is None else (mask_crop | expanded_scope_crop)
    scope = (cv.dilate(base_scope.astype(np.uint8), ker_m) > 0) & (~eff_front)
    zcfg = {
        "scale_min": SECOND_LOOK_SCALE_MIN,
        "scale_max": SECOND_LOOK_SCALE_MAX,
        "target_px": SECOND_LOOK_TARGET_PX,
        "max_side": SECOND_LOOK_MAX_SIDE,
        "max_regions": SECOND_LOOK_MAX_REGIONS,
        "min_pixels": max(24, int(round(0.0005 * int(mask_crop.sum())))),
    }

    active_rgb = rgb_crop if matte_rgb_crop is None else matte_rgb_crop
    subject_guard: dict = {"rejected_raw": False, "way_used": "dual_matte", "plain_ground_requested": bool(isolate_requested)}
    align_facts: dict = {}
    notes: list[str] = []
    candidate_alphas: dict[str, np.ndarray] = {}
    one_draft_ground: dict = {}

    def _run_dual(img):
        return cutout.dual_matte(
            img,
            scope=scope,
            zoom=zcfg,
            runner=_adapt_runner(runner, label=label),
            total_ram_gib=engines.get("total_ram_gib"),
            agree_tol=AGREE_TOL,
            priority=priority,
        )

    def _clip_scope(a):
        out_a = np.where(scope, np.clip(a, 0.0, 1.0), 0.0).astype(np.float32)
        out_a[eff_front] = 0.0
        return out_a

    def _solve_way_a():
        a_cut, info = _run_dual(active_rgb)
        g1 = _model_dropped_subject(info["a1"], mask_crop)
        g2 = _model_dropped_subject(info["a2"], mask_crop)
        subject_guard["primary"], subject_guard["secondary"] = g1, g2
        if g1["dropped"] or g2["dropped"]:
            notes.append(f"note: cutout kept p1={g1['kept_frac']:.2f} p2={g2['kept_frac']:.2f} ({g1['reason']}/{g2['reason']})")
        looks = [
            {"box": [cx0 + int(sl["box"][0]), cy0 + int(sl["box"][1]), cx0 + int(sl["box"][2]), cy0 + int(sl["box"][3])],
             "scale": sl["scale"], "resolved_px": int(sl["resolved_px"]), "still_uncertain_px": int(sl["still_uncertain_px"])}
            for sl in info["second_looks"]
        ]
        unc = [
            {"box": [cx0 + int(u["box"][0]), cy0 + int(u["box"][1]), cx0 + int(u["box"][2]), cy0 + int(u["box"][3])],
             "pixels": int(u["pixels"]), "note": f"openings in {label} not sure"}
            for u in info["uncertain"]
        ]
        return _clip_scope(a_cut), looks, unc

    def _solve_way_c(target_label: str, *, is_garment: bool):
        res = _run_one_draft_edit(
            active_rgb, mask_crop, target_label, is_garment=is_garment, ground=ground,
            one_draft_runner=one_draft_runner, plain_runner=plain_runner, seed=seed, priority=priority,
        )
        if res is None:
            return None
        draft_rgb, g_key, g_rgb = res
        one_draft_ground.update({"key": g_key, "rgb": list(g_rgb)})
        raw_a = key_plain_ground(draft_rgb, g_rgb, mask_hint=mask_crop)
        raw_u8 = np.clip(np.rint(raw_a * 255.0), 0, 255).astype(np.uint8)
        _, extras, fc = draft_join.align_thing(
            active_rgb, draft_rgb, mask=mask_crop, ground=g_rgb, extra=[raw_u8], pixel_art=pixel_art,
        )
        align_facts["one_draft"] = fc
        al_a = extras[0].astype(np.float32) / 255.0
        g_c = _model_dropped_subject(al_a, mask_crop)
        subject_guard["one_draft_check"] = g_c
        if g_c["dropped"]:
            notes.append(f"note: way C kept {g_c['kept_frac']:.2f} of mask ({g_c['reason']}, span={g_c['span_frac']})")
        return _clip_scope(al_a)

    second_looks, uncertain = [], []
    target_name = isolate_label or label
    is_g = bool(isolate_requested)

    if compare:
        a_cut, second_looks, uncertain = _solve_way_a()
        candidate_alphas["A"] = a_cut
        a_one = _solve_way_c(target_name, is_garment=is_g)
        if a_one is not None:
            candidate_alphas["C"] = a_one
        else:
            notes.append("note: way C one-draft edit did not return an image")
        if way_norm == "one_draft" and "C" in candidate_alphas:
            alpha, subject_guard["way_used"] = candidate_alphas["C"], "one_draft_aligned"
        else:
            alpha, subject_guard["way_used"] = a_cut, "dual_matte"
    elif way_norm == "one_draft" or isolate_requested:
        a_one = _solve_way_c(target_name, is_garment=is_g)
        if a_one is not None:
            alpha, candidate_alphas["C"], subject_guard["way_used"] = a_one, a_one, "one_draft_aligned"
        else:
            alpha, second_looks, uncertain = _solve_way_a()
            notes.append(f"note: one-draft edit failed for {target_name}; fell back to cutout")
            subject_guard["way_used"] = "dual_matte_after_one_draft_error"
    else:
        alpha, second_looks, uncertain = _solve_way_a()
        candidate_alphas["A"] = alpha

    return _clip_scope(alpha), second_looks, uncertain, {
        "status": "ok",
        "fault": None,
        "fault_reason": None,
        "notes": notes,
        "align_facts": align_facts,
        "one_draft_ground": one_draft_ground,
        "candidate_alphas": candidate_alphas,
        "subject_guard": subject_guard,
    }


def unmix_rim(rgb, mask, alpha, *, behind_rgb=None, owner=None, my_idx=None):
    """Delegate edge/opening rim unmixing to shared `layer_cleanup.unmix_rim`."""
    import layer_cleanup

    return layer_cleanup.unmix_rim(rgb, mask, alpha, behind_rgb=behind_rgb, owner=owner, my_idx=my_idx)


def _lookup_map(mapping, idx: int, row: dict):
    if not isinstance(mapping, dict):
        return None
    for k in (idx, row.get("name"), row.get("id")):
        if k in mapping and mapping[k] is not None:
            return mapping[k]
    return None


def render_ways_sheet(rgb, rgba_cutout, rgba_one_draft, out_path, *, label: str = "thing"):
    """Render candidate ways side by side at 1:1 on green: `[Source | A: cutout | C: one plain-ground draft]`."""
    import numpy as np
    from PIL import Image, ImageDraw

    src = np.asarray(rgb, np.uint8)[..., :3]
    h, w = src.shape[:2]
    green = np.array([0, 210, 80], dtype=np.float32)

    def _on_green(rgba):
        if rgba is None:
            return np.full((h, w, 3), 36, dtype=np.uint8)
        arr = np.asarray(rgba, dtype=np.uint8)
        a = arr[..., 3:4].astype(np.float32) / 255.0
        return np.clip(np.rint(arr[..., :3].astype(np.float32) * a + green * (1.0 - a)), 0, 255).astype(np.uint8)

    panels = [
        (src, f"{label} — source", (240, 240, 240)),
        (_on_green(rgba_cutout), "A: cutout models (unwatched default)", (200, 255, 200)),
        (_on_green(rgba_one_draft), "C: one plain-ground draft", (180, 235, 255)),
    ]
    hdr, gap, n = 28, 6, len(panels)
    canvas = np.full((hdr + h, w * n + gap * (n - 1), 3), 24, dtype=np.uint8)
    for i, (img, _, _) in enumerate(panels):
        canvas[hdr:, i * (w + gap) : i * (w + gap) + w] = img
    im = Image.fromarray(canvas)
    dr = ImageDraw.Draw(im)
    for i, (_, title, col) in enumerate(panels):
        dr.text((i * (w + gap) + 8, 7), title, fill=col)
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_p)
    return out_p


def _resolve_candidates_dir(from_candidates) -> Path:
    import json

    p = Path(from_candidates)
    if p.is_file() and p.suffix.lower() == ".json":
        doc = json.loads(p.read_text(encoding="utf-8"))
        cdir = doc.get("candidates_dir")
        if cdir:
            cp = Path(cdir)
            return cp if cp.is_absolute() else p.parent / cp
        return p.parent / "candidates"
    return p


def _save_candidates(cdir: Path, base_rgb, cand_full: dict[str, object], *, label: str, whole_behind: bool, ways_sheet_path=None, meta: dict | None = None):
    import json
    import numpy as np
    from PIL import Image

    cdir = Path(cdir)
    cdir.mkdir(parents=True, exist_ok=True)
    saved, rgba_for_sheet = [], {}
    for key in ("A", "C"):
        a = cand_full.get(key)
        if a is None:
            continue
        Image.fromarray(np.clip(np.rint(np.asarray(a, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8), "L").save(cdir / f"{key}_alpha.png")
        saved.append(key)
        u_rgb, u_a, _ = unmix_rim(base_rgb, a >= 0.5, a)
        rgba_for_sheet[key] = np.dstack([u_rgb, np.clip(np.rint(u_a * 255.0), 0, 255).astype(np.uint8)])
    if whole_behind:
        Image.fromarray(np.asarray(base_rgb, dtype=np.uint8)[..., :3], "RGB").save(cdir / "joined_rgb.png")
    (cdir / "meta.json").write_text(json.dumps({"label": label, "candidates": saved, "whole_behind": bool(whole_behind), **(meta or {})}, indent=2) + "\n", encoding="utf-8")
    if ways_sheet_path is not None and rgba_for_sheet:
        render_ways_sheet(base_rgb, rgba_for_sheet.get("A"), rgba_for_sheet.get("C"), ways_sheet_path, label=label)
    return saved


def _load_candidates(from_candidates, shape_hw: tuple[int, int]):
    import json
    import numpy as np
    from PIL import Image

    cdir = _resolve_candidates_dir(from_candidates)
    if not cdir.is_dir():
        raise ValueError(f"Candidates directory not found: {cdir}")
    h, w = shape_hw
    cands = {}
    for key in ("A", "C"):
        ap = cdir / f"{key}_alpha.png"
        if ap.is_file():
            with Image.open(ap) as im:
                arr = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
            if arr.shape != (h, w):
                raise ValueError(f"Candidate {key} shape {arr.shape} does not match canvas {(h, w)}")
            cands[key] = arr
    if not cands:
        raise ValueError(f"No candidate alphas (A/C_alpha.png) found in {cdir}")
    jp, mp = cdir / "joined_rgb.png", cdir / "meta.json"
    joined_rgb = np.asarray(Image.open(jp).convert("RGB"), dtype=np.uint8) if jp.is_file() else None
    meta = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else {}
    return cands, joined_rgb, meta


def exact(
    rgb,
    rows,
    owner,
    depth,
    *,
    runner=None,
    only=None,
    mode: str = "auto",
    way: str = "auto",
    compare: bool = False,
    candidates_dir=None,
    from_candidates=None,
    ways_sheet_path=None,
    neighbours=None,
    goes_too=None,
    place_ways=None,
    pixel_art: bool | None = None,
    return_alphas: bool = True,
    stages=None,
    behind_rgb=None,
    behind_map=None,
    peeled_map=None,
    behind_finder_map=None,
    fill_runner=None,
    fill_choose=None,
    fill_unattended: bool = True,
    fill_look=None,
    plain_runner=None,
    one_draft_runner=None,
    ground: str | None = None,
    say: str | None = None,
    seed: int = 31,
    peel: bool = True,
    isolate=None,
    source_map_out: dict | None = None,
    total_ram_gib: float | None = None,
    free_ram_gib: float | None = None,
    priority: int = 2,
):
    """Open gaps and refine edges for selected rows (front-to-back).

    Returns `(new_owner, alphas, facts)`.
    - Way A (`cutout` / `"A"`, unwatched default) and Way C (`one_draft` / `"C"`, caller choice).
    - `compare=True` builds A and C side by side (`ways.png` + `candidates/`), returning unwatched A.
    - `from_candidates` loads saved candidates on CPU and applies `way`, `neighbours`, `goes_too`, `place_ways`.
    - `stages` without `"matting"` (e.g. finder `open_lattices`) ends early without running GPU matting twice.
    """
    import numpy as np

    if mode not in ("auto", "fast", "exact"):
        raise ValueError(f"Unknown mode {mode!r}; expected 'auto', 'fast', or 'exact'")
    way_norm = _normalize_way(way)

    rgb_u8 = np.asarray(rgb, np.uint8)[..., :3]
    h, w = rgb_u8.shape[:2]
    own = np.asarray(owner, dtype=np.int32).copy()
    if own.shape != (h, w):
        raise ValueError(f"owner shape {own.shape} does not match rgb {(h, w)}")
    dep = None if depth is None else np.asarray(depth, dtype=np.float32)

    if only is None:
        targets = [i for i, r in enumerate(rows) if not _is_scene_role(r)]
    else:
        wanted = set(only)
        targets = [i for i, r in enumerate(rows) if i in wanted or r.get("name") in wanted or r.get("id") in wanted]
    targets.sort(key=lambda i: (-float(rows[i]["z"]), i) if rows[i].get("z") is not None else (-_row_depth(rows, i, dep, own == i), i))

    stage_set = set(stages) if stages is not None else None
    skip_matting = (mode == "fast") or (stage_set is not None and "matting" not in stage_set)
    engines = select_engines(total_ram_gib=total_ram_gib, free_ram_gib=free_ram_gib) if (not skip_matting and from_candidates is None) else None

    alphas = [None] * len(rows) if return_alphas else []
    facts = [
        {
            "index": i,
            "name": _row_name(rows, i),
            "status": "ok",
            "fault": None,
            "fault_reason": None,
            "notes": [],
            "gaps_opened": 0,
            "pixels_given_back": 0,
            "pixels_taken": 0,
            "given_to": {},
            "confidence": 1.0,
            "methods": [],
            "engines": ([engines["primary"], engines["secondary"]] if engines else (["candidates"] if from_candidates is not None else ["noop"])),
            "ram_fallback": (bool(engines["fallback"]) if engines else False),
            "total_ram_gib": (engines["total_ram_gib"] if engines else None),
            "peeled_input": False,
            "whole_behind": False,
            "plain_ground_requested": False,
            "subject_guard": {},
            "second_looks": [],
            "uncertain": [],
            "watched": False,
        }
        for i in range(len(rows))
    ]

    work_rgb = rgb_u8.copy()
    peeled_so_far = False
    joined_sources: dict[int, np.ndarray] = {}

    for pos, idx in enumerate(targets):
        orig_mask = own == idx
        if int(orig_mask.sum()) < 32:
            continue
        label = say.strip() if isinstance(say, str) and say.strip() and len(targets) == 1 else _row_name(rows, idx)
        front_full = _front_occluder_mask(rows, own, idx, dep)

        # Finder CPU pass (`stages=("lattice", "thin")`) or `mode="fast"` exits immediately:
        # openings are solved once in `layerwork do=gaps`, never duplicated in the finder.
        if skip_matting:
            if return_alphas:
                alphas[idx] = orig_mask.astype(np.float32)
            continue

        # Fast caller-choice path from saved candidates (0 GPU calls)
        if from_candidates is not None:
            cands, joined_rgb, cmeta = _load_candidates(from_candidates, (h, w))
            base_key = {"auto": "A", "cutout": "A", "one_draft": "C"}[way_norm]
            if base_key not in cands:
                raise ValueError(f"Requested way {way!r} ({base_key}) is not in saved candidates {sorted(cands)}")
            chosen_a, applied_places = blend_place_alphas(cands[base_key], cands, neighbours=neighbours, goes_too=goes_too, places=place_ways)
            whole_behind = bool(cmeta.get("whole_behind") and joined_rgb is not None and front_full.any())
            if whole_behind:
                joined_sources[idx] = joined_rgb
                if isinstance(source_map_out, dict):
                    source_map_out[idx] = joined_rgb
            else:
                chosen_a[front_full] = 0.0
            chosen_a, grid_info = snap_alpha_to_pixel_grid(chosen_a, rgb_u8, pixel_art=pixel_art)
            if not whole_behind:
                chosen_a[front_full] = 0.0
            opened_full = orig_mask & (chosen_a < 0.5)
            new_own, given_to = _reassign_gaps(rgb_u8, rows, own, idx, opened_full, dep)
            scene_or_behind = np.isin(own, [j for j in np.unique(own) if int(j) >= 0 and int(j) != idx and _is_scene_role(rows[int(j)])])
            taken_full = (~orig_mask) & (~front_full) & scene_or_behind & (chosen_a >= 0.5)
            if taken_full.any():
                new_own[taken_full] = idx
            own = new_own
            f = facts[idx]
            f.update(
                gaps_opened=int(opened_full.sum()),
                pixels_given_back=int(opened_full.sum()),
                pixels_taken=int(taken_full.sum()),
                given_to=given_to,
                whole_behind=whole_behind,
                peeled_input=whole_behind,
                way_chosen=base_key,
                place_overrides=applied_places,
                watched=bool(applied_places) or way_norm != "auto",
                methods=[f"choice_{base_key}", *(["place_blend"] if applied_places else []), *(["pixel_grid_snap"] if grid_info else [])],
            )
            if grid_info:
                f["pixel_grid"] = grid_info
            if whole_behind:
                f["hidden_pixels"] = int(((chosen_a >= 0.5) & front_full).sum())
            if return_alphas:
                behind_i = _lookup_map(behind_map, idx, rows[idx])
                if behind_i is None and behind_rgb is not None and (len(targets) == 1 or pos == 0):
                    behind_i = behind_rgb
                if behind_i is not None and not grid_info:
                    base_for_unmix = joined_rgb if whole_behind else rgb_u8
                    _, chosen_a, u_st = unmix_rim(base_for_unmix, (chosen_a >= 0.5) if whole_behind else (own == idx), chosen_a, behind_rgb=behind_i, owner=own, my_idx=idx)
                    f["rim_unmix"] = u_st
                alphas[idx] = chosen_a
            continue

        # Behind-cover join when a peeled picture is available
        peeled_override = _lookup_map(peeled_map, idx, rows[idx])
        if peeled_override is not None:
            peeled_draft, used_peeled = np.asarray(peeled_override, dtype=np.uint8)[..., :3], True
        elif peel and peeled_so_far and front_full.any():
            peeled_draft, used_peeled = work_rgb, True
        else:
            peeled_draft, used_peeled = None, False

        whole_behind = bool(used_peeled and front_full.any())
        if not whole_behind and not (orig_mask & (~front_full)).any():
            if return_alphas:
                alphas[idx] = orig_mask.astype(np.float32)
            continue

        join_facts = {}
        if whole_behind:
            joined_rgb, _, sw_u8, join_facts = join_behind_picture(rgb_u8, peeled_draft, front_full, orig_mask, pixel_art=pixel_art)
            joined_rgb[(sw_u8 == 255) & (~front_full)] = rgb_u8[(sw_u8 == 255) & (~front_full)]
            joined_sources[idx] = joined_rgb
            if isinstance(source_map_out, dict):
                source_map_out[idx] = joined_rgb
            guide_mask = _bridge_behind_mask(orig_mask, front_full, behind_finder_mask=_lookup_map(behind_finder_map, idx, rows[idx]))
            matte_full = joined_rgb
        else:
            guide_mask = orig_mask
            matte_full = peeled_draft if used_peeled else rgb_u8

        clipped_sides = _detect_clipped_sides(orig_mask) if not whole_behind else []
        expanded_full = _expand_clipped_scope(orig_mask, clipped_sides, front_full) if clipped_sides else None
        crop_guide = (guide_mask | expanded_full) if expanded_full is not None else guide_mask
        cb = _crop_box(crop_guide, pad_frac=0.14, min_pad=24)
        x0, y0, x1, y1 = cb
        rgb_c = matte_full[y0:y1, x0:x1] if whole_behind else rgb_u8[y0:y1, x0:x1]
        matte_c, mask_c = matte_full[y0:y1, x0:x1], guide_mask[y0:y1, x0:x1]
        exp_c = expanded_full[y0:y1, x0:x1] if expanded_full is not None else None
        vis_mask_c, own_c = orig_mask[y0:y1, x0:x1], own[y0:y1, x0:x1]
        dep_c = dep[y0:y1, x0:x1] if dep is not None else None
        front_c = front_full[y0:y1, x0:x1]

        # Reuse already-painted behind plate if supplied; only call fill_behind with unattended/choose
        behind_i = _lookup_map(behind_map, idx, rows[idx])
        if behind_i is None and behind_rgb is not None and (len(targets) == 1 or pos == 0):
            behind_i = behind_rgb
        has_behind_target = any(
            (own == j).any() and (_front_occluder_mask(rows, own, j, dep) & orig_mask).any()
            for j in targets[pos + 1 :]
        )
        if behind_i is None and (fill_runner is not None or (peel and has_behind_target and runner is None)):
            import layer_fill_shared

            fb_kw = {"runner": fill_runner, "priority": priority}
            fb_sig = inspect.signature(layer_fill_shared.fill_behind)
            fb_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in fb_sig.parameters.values())
            if (fb_varkw or "look" in fb_sig.parameters) and fill_look is not None:
                fb_kw["look"] = fill_look
            if (fb_varkw or "choose" in fb_sig.parameters) and fill_choose is not None:
                fb_kw["choose"] = fill_choose
            elif fb_varkw or "unattended" in fb_sig.parameters:
                fb_kw["unattended"] = bool(fill_unattended)
            fill_res = layer_fill_shared.fill_behind(matte_full, orig_mask, label, **fb_kw)
            if fill_res.get("status") in layer_fill_shared.DRAWN and fill_res.get("image") is not None:
                behind_i = fill_res["image"]
            facts[idx]["fill_behind"] = {
                k: fill_res.get(k) for k in ("status", "proposal", "reason", "sheet", "candidates", "review_state") if fill_res.get(k) is not None
            }
            if fill_res.get("status") == "choose":
                facts[idx].setdefault("notes", []).append("fill_behind_choose")

        iso_req, iso_label = _isolate_request(rows[idx], idx, isolate)
        soft_c, second_looks, uncertain, extra = _solve_dual_matte(
            rgb_c, mask_c, front_c, cb, label=label, engines=engines, runner=runner, priority=priority,
            matte_rgb_crop=matte_c, plain_runner=plain_runner, one_draft_runner=one_draft_runner,
            ground=ground, way=way_norm, compare=compare, seed=seed,
            isolate_requested=iso_req, isolate_label=iso_label, keep_under_front=whole_behind,
            expanded_scope_crop=exp_c, pixel_art=pixel_art,
        )

        cand_full: dict[str, np.ndarray] = {}
        for ck, ca_c in (extra.get("candidate_alphas") or {}).items():
            cf = np.zeros((h, w), dtype=np.float32)
            cf[y0:y1, x0:x1] = ca_c
            cand_full[ck] = cf

        a_full = np.zeros((h, w), dtype=np.float32)
        a_full[y0:y1, x0:x1] = soft_c
        applied_places = []
        if neighbours is not None or goes_too is not None or place_ways is not None:
            a_full, applied_places = blend_place_alphas(a_full, cand_full, neighbours=neighbours, goes_too=goes_too, places=place_ways)
            if not whole_behind:
                a_full[front_full] = 0.0
        a_full, grid_info = snap_alpha_to_pixel_grid(a_full, rgb_u8, pixel_art=pixel_art)
        if not whole_behind:
            a_full[front_full] = 0.0
        soft_c = a_full[y0:y1, x0:x1]

        saved_cands = []
        if (compare or candidates_dir is not None or ways_sheet_path is not None) and cand_full:
            base_for_sheet = matte_full if whole_behind else rgb_u8
            if candidates_dir is not None:
                cdir_i = Path(candidates_dir) if len(targets) == 1 else Path(candidates_dir) / _row_name(rows, idx)
                saved_cands = _save_candidates(
                    cdir_i, base_for_sheet, cand_full, label=label, whole_behind=whole_behind,
                    ways_sheet_path=ways_sheet_path,
                    meta={"align_facts": extra.get("align_facts"), "one_draft_ground": extra.get("one_draft_ground")},
                )
            elif ways_sheet_path is not None:
                rgba_s = {}
                for key in ("A", "C"):
                    if key in cand_full:
                        u_rgb, u_a, _ = unmix_rim(base_for_sheet, cand_full[key] >= 0.5, cand_full[key])
                        rgba_s[key] = np.dstack([u_rgb, np.clip(np.rint(u_a * 255.0), 0, 255).astype(np.uint8)])
                render_ways_sheet(base_for_sheet, rgba_s.get("A"), rgba_s.get("C"), ways_sheet_path, label=label)

        opened_c = vis_mask_c & (soft_c < 0.5)
        new_own_c, given_to = _reassign_gaps(rgb_c, rows, own_c, idx, opened_c, dep_c)
        scene_or_behind = np.isin(own_c, [j for j in np.unique(own_c) if int(j) >= 0 and int(j) != idx and _is_scene_role(rows[int(j)])])
        taken_c = (~vis_mask_c) & (~front_c) & scene_or_behind & (soft_c >= 0.5)
        if taken_c.any():
            new_own_c[taken_c] = idx
        own[y0:y1, x0:x1] = new_own_c

        f = facts[idx]
        f.update(
            gaps_opened=int(opened_c.sum()),
            pixels_given_back=int(opened_c.sum()),
            pixels_taken=int(taken_c.sum()),
            given_to=given_to,
            peeled_input=used_peeled,
            whole_behind=whole_behind,
            clipped_sides=clipped_sides,
            outline_expanded=bool(clipped_sides),
            plain_ground_requested=bool(iso_req),
            notes=[*f.get("notes", ()), *list(extra.get("notes") or [])],
            subject_guard=extra["subject_guard"],
            watched=bool(applied_places) or way_norm != "auto",
            second_looks=second_looks,
            uncertain=uncertain,
            confidence=round(1.0 - min(0.5, sum(u["pixels"] for u in uncertain) / max(1, int(orig_mask.sum()))), 3),
            methods=[
                engines["primary"],
                engines["secondary"],
                *([extra["subject_guard"]["way_used"]] if extra["subject_guard"].get("way_used") not in (None, "dual_matte") else []),
                *(["peeled_front_to_back", "draft_join"] if whole_behind else (["peeled_front_to_back"] if used_peeled else [])),
                *(["second_look_2x_3x"] if second_looks else []),
                *(["place_blend"] if applied_places else []),
                *(["pixel_grid_snap"] if grid_info else []),
            ],
        )
        if whole_behind:
            f["hidden_pixels"] = int(((soft_c >= 0.5) & front_c).sum())
            f["join_facts"] = join_facts
        if extra.get("one_draft_ground"):
            f["one_draft_ground"] = extra["one_draft_ground"]
        if saved_cands:
            f["candidates"] = saved_cands
        if applied_places:
            f["place_overrides"] = applied_places
        if grid_info:
            f["pixel_grid"] = grid_info
        if extra["align_facts"] or join_facts.get("thing_align"):
            f["align_facts"] = {**({"behind_draft": join_facts["thing_align"]} if join_facts.get("thing_align") else {}), **extra["align_facts"]}

        if return_alphas:
            if behind_i is not None and not grid_info:
                base_for_unmix = matte_full if whole_behind else rgb_u8
                _, a_full, u_st = unmix_rim(base_for_unmix, (a_full >= 0.5) if whole_behind else (own == idx), a_full, behind_rgb=behind_i, owner=own, my_idx=idx)
                f["rim_unmix"] = u_st
            alphas[idx] = a_full

        if peel and behind_i is not None:
            b_arr = np.asarray(behind_i, dtype=np.uint8)[..., :3]
            if b_arr.shape[:2] == (h, w):
                work_rgb, peeled_so_far = b_arr, True

    if return_alphas:
        for i in range(len(rows)):
            if alphas[i] is None:
                alphas[i] = (own == i).astype(np.float32)

    return own, alphas, facts

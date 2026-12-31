"""Joint under-painting built on the shared 1.0 primitives (`layer_rounds.lift`, `layer_fill_shared`, `draft_join`, `cutout.dual_matte`).

Two measured kinds of joint (never decided by English part names):
- Type A (`cover`): one part covers another (skirt over leg, sleeve/cuff over wrist, boot over ankle,
  scarf over coat, lid over box). Cover removed via `layer_fill_shared.fill_behind`, aligned and
  tone-matched via unchanged `draft_join.join`, outlined via `cutout.dual_matte`, and kept as a
  rounded stump up to ~1 limb width inside the cover's edge (with the cover hiding the rest in every
  requested pose; exact at rest <= 1/255).
- Type B (`divided`): one continuous surface divided at a pivot (elbow, knee, jaw/beak, pliers/shears,
  wing or tail at root). Both parts keep the joint via a rig-artist round cap around the pivot using
  the source's own pixels (exact at rest <= 1/255, zero model paint needed inside the cap).
- Lifting the limb off what lies behind it delegates directly to `layer_rounds.lift` (`layer_matte.against`
  for clean unmixed edges + `layer_build.owners` for assigning newly uncovered pixels to the carrier or
  scene layers beneath).
- Opening behind both (`apply_opening_layer`): mouth, chest or bag interior placed as its own layer
  behind both parts via `layer_fill_shared.fill_behind`.

Every outline is checked for straight finder/box cuts (`check_straight_cuts`) before turning.
`audit` returns measured notes only and never refuses or auto-selects candidates.
"""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

import cutout
import draft_join
import hidden_drafts
import layer_cleanup
import layer_fill_shared
import layer_motion
import layer_move
import layer_rounds
import layer_steps
import layer_tree
import layerset
import removal_drafts

REST_MAX_DIFF = 1
GROUNDS = {
    "white": (255, 255, 255),
    "black": (0, 0, 0),
    "magenta": (255, 0, 255),
    "grey": (128, 128, 128),
}


# ---------------------------------------------------------------------------
# Core geometry, tree, stiffness & pose helpers (migrated from removed joint_paint)
# ---------------------------------------------------------------------------

def capsule(shape: tuple[int, int], a, b, r: float, start: float | None = None) -> np.ndarray:
    """Filled capsule (or disk when a == b) on an `(H, W)` boolean mask."""
    y, x = np.ogrid[:shape[0], :shape[1]]
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    dx, dy = bx - ax, by - ay
    length2 = dx * dx + dy * dy
    if length2 < 1e-9:
        return (x - ax) ** 2 + (y - ay) ** 2 <= r * r
    t = ((x - ax) * dx + (y - ay) * dy) / length2
    tc = np.clip(t, 0.0, 1.0)
    px, py = ax + tc * dx, ay + tc * dy
    mask = (x - px) ** 2 + (y - py) ** 2 <= r * r
    if start is not None:
        mask &= t >= float(start)
    return mask


def _tree_rows(tree: dict | None) -> list[dict]:
    if not tree:
        return []
    return list(tree.get("parts") or ())


def _seen_carrier(layers: layerset.LayerSet, parts: dict[str, dict], row: dict) -> str | None:
    """Walk up `parent` to the nearest ancestor present as a layer."""
    cur = row.get("parent")
    seen = set()
    names = set(layers.names())
    while cur and cur not in seen:
        if cur in names:
            return cur
        seen.add(cur)
        cur = (parts.get(cur) or {}).get("parent")
    return None


def _behind(own: np.ndarray, cover: np.ndarray) -> np.ndarray:
    """Pixels of `cover` flanked on opposite sides (horizontally or vertically) by `own`."""
    if not own.any() or not cover.any():
        return np.zeros_like(cover, dtype=bool)
    left = np.maximum.accumulate(own, axis=1)
    right = np.maximum.accumulate(own[:, ::-1], axis=1)[:, ::-1]
    top = np.maximum.accumulate(own, axis=0)
    bottom = np.maximum.accumulate(own[::-1, :], axis=0)[::-1]
    return cover & ((left & right) | (top & bottom))


def _record_made(layer, mask: np.ndarray, way_record: dict) -> None:
    """Attach `made`/`completed` masks and provenance way entry onto a Layer (1-based `made` index into `ways`)."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return
    if layer.made is None:
        layer.made = np.zeros(m.shape, dtype=np.uint8)
    else:
        layer.made = np.asarray(layer.made, dtype=np.uint8).copy()
    rec = dict(way_record) if way_record else {"way": "given"}
    layer.ways.append(rec)
    way_id = min(255, len(layer.ways))
    layer.made[m] = way_id
    layer.completed = layer.made > 0


def _part_px(frac: float, ref_half: float, lo: int = 1) -> int:
    """Scale-invariant pixel length tied to the measured part half-width `ref_half`."""
    return max(int(lo), int(round(float(frac) * max(1.0, float(ref_half)))))


def _measure_paint_noise(rgb: np.ndarray, mask: np.ndarray, ref_half: float = 25.0) -> float:
    """Measure local paint/grain noise at a part-proportional scale (max-channel byte RGB median residual)."""
    m = np.asarray(mask, dtype=bool)
    if int(m.sum()) < 8:
        return 2.0
    sigma = max(0.75, 0.04 * max(1.0, float(ref_half)))
    pad = max(2, int(math.ceil(2.5 * sigma)))
    ys, xs = np.nonzero(m)
    y0, y1 = max(0, int(ys.min()) - pad), min(rgb.shape[0], int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(rgb.shape[1], int(xs.max()) + pad + 1)
    crop = rgb[y0:y1, x0:x1].astype(np.float32)
    smooth = cv2.GaussianBlur(crop, (0, 0), sigma)
    res = np.abs(crop - smooth).max(axis=2)
    vals = res[m[y0:y1, x0:x1]]
    return max(1.0, float(np.median(vals)))


def _measure_lab_noise(rgb: np.ndarray, mask: np.ndarray, ref_half: float = 25.0) -> float:
    """Measure local paint noise in Lab units at a part-proportional scale inside `mask`."""
    m = np.asarray(mask, dtype=bool)
    if int(m.sum()) < 8:
        return 1.5
    sigma = max(0.75, 0.04 * max(1.0, float(ref_half)))
    pad = max(2, int(math.ceil(2.5 * sigma)))
    ys, xs = np.nonzero(m)
    y0, y1 = max(0, int(ys.min()) - pad), min(rgb.shape[0], int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(rgb.shape[1], int(xs.max()) + pad + 1)
    crop = rgb[y0:y1, x0:x1].astype(np.float32) / 255.0
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB)
    smooth = cv2.GaussianBlur(lab, (0, 0), sigma)
    res = np.linalg.norm(lab - smooth, axis=2)
    return max(0.5, float(np.median(res[m[y0:y1, x0:x1]])))


def _limb_axis_and_width(own: np.ndarray, joint_xy, default_half: float) -> tuple[np.ndarray, float]:
    """Measure local limb direction and half-width near `joint_xy` from the visible silhouette."""
    h, w = own.shape
    j = np.asarray(joint_xy, dtype=np.float64)
    dh = max(2.0, float(default_half or 32.0))
    r = 2.8 * dh
    near = own & capsule((h, w), j + 0.5, j + 0.5, r)
    ys, xs = np.nonzero(near)
    min_pts = max(8, int(round(0.06 * dh * dh)))
    if len(xs) < min_pts:
        return np.array([0.0, 1.0], dtype=np.float64), dh
    pts = np.column_stack([xs.astype(np.float64) - j[0], ys.astype(np.float64) - j[1]])
    mean_v = pts.mean(axis=0)
    norm_m = float(np.linalg.norm(mean_v))
    if norm_m >= max(1.0, 0.06 * dh):
        axis = mean_v / norm_m
    else:
        cov = np.cov(pts.T)
        vals, vecs = np.linalg.eigh(cov)
        axis = vecs[:, int(np.argmax(vals))]
    perp = np.array([-axis[1], axis[0]], dtype=np.float64)
    proj_a = pts @ axis
    band = (proj_a >= 0.0) & (proj_a <= 1.4 * dh)
    sub = pts[band] if int(band.sum()) >= min_pts else pts
    proj_p = sub @ perp
    half = 0.5 * float(np.percentile(proj_p, 96) - np.percentile(proj_p, 4))
    half = max(2.0, min(half, 2.5 * dh))
    return axis, float(half)


def render_pose(layers: layerset.LayerSet, tree: dict, values: dict[str, float],
                *, names: set[str] | None = None,
                box: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """Composite `layers` (or a subset `names`) at pose `values`, optionally inside ROI `box`, via `layer_move.Stack`."""
    return _render_pose(layer_move.Stack(layers, tree=tree), values, names=names, box=box)


def _render_pose(stack, values, *, names=None, box=None):
    crop = [0, 0, stack.w, stack.h] if box is None else [int(v) for v in box]
    use_names = [n for n in stack.names if n in names] if names is not None else None
    pre = stack.stack(values, crop, names=use_names)
    a = np.clip(pre[..., 3], 0.0, 1.0)
    rgb = np.divide(pre[..., :3], np.maximum(a[..., None], 1e-6), where=a[..., None] > 1e-6, out=np.zeros_like(pre[..., :3]))
    return np.dstack([np.clip(np.rint(rgb * 255.0), 0, 255), np.clip(np.rint(a * 255.0), 0, 255)]).astype(np.uint8)


def composite_on_ground(rgba: np.ndarray, ground_rgb: tuple[int, int, int]) -> np.ndarray:
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    bg = np.asarray(ground_rgb, dtype=np.float32)[None, None, :]
    return np.clip(np.rint(rgba[..., :3].astype(np.float32) * a + bg * (1.0 - a)), 0, 255).astype(np.uint8)


def _motion_angles(lo: float, hi: float, step: float = 5.0) -> np.ndarray:
    span = max(0.0, hi - lo)
    n = max(3, int(math.ceil(span / max(1.0, step))) + 1)
    arr = np.linspace(lo, hi, n, dtype=np.float64)
    if not np.any(np.abs(arr) < 1e-6) and lo <= 0.0 <= hi:
        arr = np.sort(np.append(arr, 0.0))
    return arr


def _joint_window(layers: layerset.LayerSet, tree: dict, driver: str, parent_name: str,
                  pivot: np.ndarray, half: float, angles: np.ndarray,
                  *, front: bool = False) -> tuple[int, int, int, int]:
    """Tight ROI enclosing the joint's swept child and carrier neighbourhood."""
    h, w = layers.height, layers.width
    cb = layers.get(driver).bbox()
    pb = layers.get(parent_name).bbox()
    if cb is None:
        return (0, 0, w, h)
    cx0, cy0, cx1, cy1 = cb
    corners = np.array([
        [cx0, cy0], [cx1, cy0], [cx1, cy1], [cx0, cy1],
        [pivot[0] - 3.0 * half, pivot[1] - 3.0 * half],
        [pivot[0] + 3.0 * half, pivot[1] + 3.0 * half],
    ], dtype=np.float64)
    all_pts = [corners]
    for ang in (float(angles[0]), float(angles[-1]), 0.5 * float(angles[0] + angles[-1])):
        if abs(ang) > 1e-6:
            all_pts.append(layer_motion.points(tree, driver, {driver: ang}, corners[:4]))
    pts = np.vstack(all_pts)
    pad = max(4, int(round(max(1.5 * half, 0.35 * max(cx1 - cx0, cy1 - cy0) if front else 0.0))))
    x0 = int(math.floor(float(pts[:, 0].min()) - pad))
    y0 = int(math.floor(float(pts[:, 1].min()) - pad))
    x1 = int(math.ceil(float(pts[:, 0].max()) + pad))
    y1 = int(math.ceil(float(pts[:, 1].max()) + pad))
    if pb is not None and front:
        px0, py0, px1, py1 = pb
        x0 = min(x0, max(px0, cx0 - max(pad, int(round(2.5 * half)))))
        y0 = min(y0, max(py0, cy0 - max(pad, int(round(2.5 * half)))))
        x1 = max(x1, min(px1, cx1 + max(pad, int(round(2.5 * half)))))
        y1 = max(y1, min(py1, cy1 + max(pad, int(round(2.5 * half)))))
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, max(x0 + 4, x1)), min(h, max(y0 + 4, y1))
    return (x0, y0, x1, y1)


def _covered_at_rest_mask(source_layers: layerset.LayerSet, target_name: str) -> np.ndarray:
    """Exact pixels where layers above `target_name` are opaque at rest (transmittance <= 1/255)."""
    from layer_work import cover

    return cover(source_layers, target_name, omit_roles=("shadow",)) >= 1 - REST_MAX_DIFF / 255.0 - 1e-12


# ---------------------------------------------------------------------------
# Cause 1: Shared cutout outline (`cutout.dual_matte`) + straight-cut check
# ---------------------------------------------------------------------------

def tight_cut_box(layers: layerset.LayerSet, tree: dict, driver: str,
                  *, parent_name: str | None = None, pad_share: float = 0.22) -> tuple[int, int, int, int]:
    """Tight bounding box around the target part and covering joint region for cutout extraction."""
    rows = _tree_rows(tree)
    parts = {r["name"]: r for r in rows}
    row = parts[driver]
    parent_name = parent_name or _seen_carrier(layers, parts, row) or row["parent"]
    order_names = [la.name for la in layers.ordered()]
    front = order_names.index(driver) > order_names.index(parent_name)
    target_name = parent_name if front else driver
    t_la = layers.get(target_name)
    pin = row["joint"]
    px, py = float(pin["x"]), float(pin["y"])
    half = float(pin.get("half") or 32.0)

    ys, xs = np.nonzero(t_la.alpha >= 16)
    if len(xs):
        x0 = min(int(xs.min()), int(math.floor(px - 2.2 * half)))
        y0 = min(int(ys.min()), int(math.floor(py - 2.2 * half)))
        x1 = max(int(xs.max()) + 1, int(math.ceil(px + 2.2 * half)))
        y1 = max(int(ys.max()) + 1, int(math.ceil(py + 2.2 * half)))
    else:
        x0, y0 = int(math.floor(px - 3.0 * half)), int(math.floor(py - 3.0 * half))
        x1, y1 = int(math.ceil(px + 3.0 * half)), int(math.ceil(py + 3.0 * half))
    pad = max(16, int(round(pad_share * max(x1 - x0, y1 - y0))))
    return (
        max(0, x0 - pad),
        max(0, y0 - pad),
        min(layers.width, x1 + pad),
        min(layers.height, y1 + pad),
    )


def extract_outline(crop_rgb: np.ndarray, *, scope: np.ndarray | None = None,
                    secondary: str | None = None, zoom: bool | dict = True,
                    runner=None, device: str = "auto", priority: int = 2,
                    use_broker: bool = True) -> tuple[np.ndarray, dict]:
    """Extract a soft part outline via the ONE shared two-look helper (`cutout.dual_matte`)."""
    alpha_f, info = cutout.dual_matte(
        crop_rgb,
        scope=scope,
        zoom=zoom,
        secondary=secondary,
        runner=runner,
        device=device,
        priority=priority,
        use_broker=use_broker,
        keep_inputs=False,
    )
    alpha_u8 = np.clip(np.rint(alpha_f * 255.0), 0, 255).astype(np.uint8)
    return alpha_u8, info


def place_cutout_on_canvas(cutout_rgba: np.ndarray, crop_box: tuple[int, int, int, int],
                           canvas_hw: tuple[int, int]) -> np.ndarray:
    """Place a tight-crop cutout RGBA (or alpha L) back onto the full canvas `(H, W, 4)`."""
    x0, y0, x1, y1 = crop_box
    cw, ch = x1 - x0, y1 - y0
    arr = np.asarray(cutout_rgba, dtype=np.uint8)
    if arr.ndim == 2:
        if arr.shape != (ch, cw):
            arr = np.asarray(Image.fromarray(arr).resize((cw, ch), Image.Resampling.LANCZOS))
        full = np.zeros((canvas_hw[0], canvas_hw[1]), dtype=np.uint8)
        full[y0:y1, x0:x1] = arr
        return full
    if arr.shape[1] != cw or arr.shape[0] != ch:
        arr = np.asarray(Image.fromarray(arr).resize((cw, ch), Image.Resampling.LANCZOS))
    full = np.zeros((canvas_hw[0], canvas_hw[1], 4), dtype=np.uint8)
    full[y0:y1, x0:x1] = arr
    return full


def check_straight_cuts(mask: np.ndarray, *, contact_seam: np.ndarray | None = None,
                        half: float = 32.0, min_run_px: int | None = None) -> dict:
    """Detect unnatural straight finder/box cuts along the outer silhouette of a part BEFORE turning.

    Ignores:
    - Pixels touching the image canvas border (natural framing).
    - Pixels on the intentional joint contact seam (`contact_seam`), where two parts meet.

    Flags any long horizontal or vertical straight cut segment (>= `max(28, 0.65*half)` px)
    on the free outer silhouette so bad base cuts are sent back instead of turned.
    """
    m = np.asarray(mask, dtype=bool)
    h, w = m.shape
    half_f = max(2.0, float(half or 32.0))
    min_len = int(min_run_px) if min_run_px is not None else max(4, int(round(0.65 * half_f)))
    if not m.any():
        return {"ok": False, "straight_cuts": [], "reason": "empty mask"}

    perim = m & ~ndimage.binary_erosion(m, border_value=0)
    b_px = _part_px(0.08, half_f, lo=1)
    border = np.zeros((h, w), dtype=bool)
    border[:b_px, :] = border[-b_px:, :] = border[:, :b_px] = border[:, -b_px:] = True
    free_perim = perim & ~border
    if contact_seam is not None:
        free_perim &= ~ndimage.binary_dilation(np.asarray(contact_seam, dtype=bool), iterations=_part_px(0.12, half_f, lo=1))

    cuts = []
    # Check horizontal straight runs (finder box top/bottom cut)
    for y in np.flatnonzero(free_perim.any(axis=1)):
        xs = np.flatnonzero(free_perim[y])
        if len(xs) < min_len:
            continue
        splits = np.where(np.diff(xs) > 1)[0] + 1
        for seg in np.split(xs, splits):
            if len(seg) >= min_len:
                cuts.append({"axis": "horizontal", "y": int(y), "x0": int(seg[0]), "x1": int(seg[-1]), "length_px": int(len(seg))})
    # Check vertical straight runs (finder box left/right cut)
    for x in np.flatnonzero(free_perim.any(axis=0)):
        ys = np.flatnonzero(free_perim[:, x])
        if len(ys) < min_len:
            continue
        splits = np.where(np.diff(ys) > 1)[0] + 1
        for seg in np.split(ys, splits):
            if len(seg) >= min_len:
                cuts.append({"axis": "vertical", "x": int(x), "y0": int(seg[0]), "y1": int(seg[-1]), "length_px": int(len(seg))})
    return {
        "ok": len(cuts) == 0,
        "straight_cuts": cuts[:24],
        "count": len(cuts),
        "min_run_px": min_len,
    }


# ---------------------------------------------------------------------------
# Measured Joint Kind Classifier (NEVER uses English part names)
# ---------------------------------------------------------------------------

def classify_joint_kind(source_layers: layerset.LayerSet, tree: dict, driver: str,
                        *, parent_name: str | None = None) -> dict:
    """Decide joint kind purely from measured pixels and geometry (NEVER English part names):

    - `'cover'` (Type A): one part lies over another (skirt over leg, cuff over wrist,
      scarf over coat, boot over ankle, lid over box).
    - `'divided'` (Type B): one continuous surface divided at a pivot (jaw/beak, bare elbow,
      bare knee, shears/pliers hinge, wing/tail at root).
    """
    rows = _tree_rows(tree)
    parts = {r["name"]: r for r in rows}
    row = parts[driver]
    parent_name = parent_name or _seen_carrier(source_layers, parts, row) or row["parent"]
    parent_row = parts.get(parent_name, {})

    order_names = [la.name for la in source_layers.ordered()]
    front = order_names.index(driver) > order_names.index(parent_name)
    cover_name = driver if front else parent_name
    back_name = parent_name if front else driver

    for r in (row, parent_row):
        explicit = str(r.get("joint_kind") or "").strip().lower()
        if explicit in ("cover", "divided"):
            return {
                "kind": explicit,
                "source": "caller",
                "front": front,
                "cover_layer": cover_name,
                "back_layer": back_name,
            }

    pin = row["joint"]
    pivot = np.array([float(pin["x"]), float(pin["y"])], dtype=np.float64)
    half = max(2.0, float(pin.get("half") or 32.0))
    lo, hi = map(float, row["motion"]["range"])
    roi = _joint_window(source_layers, tree, driver, parent_name, pivot, half, np.array([lo, 0.0, hi]), front=front)
    x0, y0, x1, y1 = roi
    sl = (slice(y0, y1), slice(x0, x1))

    c_rgba = source_layers.get(cover_name).rgba[sl]
    b_rgba = source_layers.get(back_name).rgba[sl]
    c_own = c_rgba[..., 3] >= 128
    b_own = b_rgba[..., 3] >= 128

    bridge_px = int(_behind(b_own, c_own).sum()) if (b_own.any() and c_own.any()) else 0
    bridge_share = bridge_px / max(1.0, float(c_own.sum()))

    # Scale-invariant contact bands proportional to `half` (no fixed pixel floors or Lab clamps)
    band = _part_px(0.30, half, lo=2)
    skip_rim = _part_px(0.03, half, lo=1)
    erode_in = _part_px(0.06, half, lo=1)
    c_near = c_own & ndimage.binary_dilation(b_own, iterations=band) & ~ndimage.binary_dilation(b_own, iterations=skip_rim)
    b_near = b_own & ndimage.binary_dilation(c_own, iterations=band) & ~ndimage.binary_dilation(c_own, iterations=skip_rim)
    c_in = c_near & ndimage.binary_erosion(c_own | b_own, iterations=erode_in)
    b_in = b_near & ndimage.binary_erosion(c_own | b_own, iterations=erode_in)
    min_samp = max(4, int(round(0.25 * band * band)))
    if int(c_in.sum()) >= min_samp:
        c_near = c_in
    if int(b_in.sum()) >= min_samp:
        b_near = b_in

    contact_de = 0.0
    local_spread = 0.0
    lab_noise = 0.0
    step_limit = 0.0
    enough_samples = int(c_near.sum()) >= max(4, min_samp // 2) and int(b_near.sum()) >= max(4, min_samp // 2)
    if enough_samples:
        c_lab = cv2.cvtColor((c_rgba[c_near, :3].astype(np.float32) / 255.0)[None, ...], cv2.COLOR_RGB2LAB)[0]
        b_lab = cv2.cvtColor((b_rgba[b_near, :3].astype(np.float32) / 255.0)[None, ...], cv2.COLOR_RGB2LAB)[0]
        c_med = np.median(c_lab, axis=0)
        b_med = np.median(b_lab, axis=0)
        contact_de = float(np.linalg.norm(c_med - b_med))
        c_iqr = float(np.percentile(np.linalg.norm(c_lab - c_med, axis=1), 75))
        b_iqr = float(np.percentile(np.linalg.norm(b_lab - b_med, axis=1), 75))
        local_spread = max(c_iqr, b_iqr)
        lab_noise = max(
            _measure_lab_noise(c_rgba[..., :3], c_near, ref_half=half),
            _measure_lab_noise(b_rgba[..., :3], b_near, ref_half=half),
        )
        # Purely picture-measured separation: two sides differ when their median Lab jump
        # exceeds both sides' own local surface spread plus measured paint noise.
        step_limit = 1.35 * local_spread + 2.5 * lab_noise

    is_cover = (bridge_share >= 0.15) or (enough_samples and contact_de > step_limit)
    return {
        "kind": "cover" if is_cover else "divided",
        "source": "measured",
        "front": front,
        "cover_layer": cover_name,
        "back_layer": back_name,
        "contact_de": round(contact_de, 2),
        "local_spread": round(local_spread, 2),
        "lab_noise": round(lab_noise, 2),
        "step_limit": round(step_limit, 2),
        "bridge_share": round(bridge_share, 3),
    }


# ---------------------------------------------------------------------------
# Exact Rest Hiding (via shared `layer_cleanup.rest_error`)
# ---------------------------------------------------------------------------

def _solve_under_soft_edge(src_comp_rgb: np.ndarray, top_rgba: np.ndarray,
                           paint_rgb: np.ndarray, mask: np.ndarray,
                           max_diff: int = REST_MAX_DIFF) -> tuple[np.ndarray, np.ndarray]:
    """Solve opaque (`alpha=255`) underlying RGB under a semi-transparent front edge so
    `top_rgba OVER solved` matches `src_comp_rgb` within `max_diff` (`<= 1/255`).

    Uses `paint_rgb` wherever it already satisfies exact rest, and falls back to the
    exact algebraic unmix `(src - a_f * top) / (1 - a_f)` (preserving the drawing's line)
    where `0 < a_f < 1`. Returns `(solved_rgb, ok_mask)`.
    """
    out_rgb = paint_rgb.copy()
    ok = np.zeros(mask.shape, dtype=bool)
    if not mask.any():
        return out_rgb, ok
    top_a = top_rgba[..., 3]
    soft = mask & (top_a > 0) & (top_a < 255)
    solid = mask & (top_a == 255)
    ok[solid] = True
    if not soft.any():
        return out_rgb, ok
    af = top_a[soft].astype(np.float32)[..., None] / 255.0
    src_f = src_comp_rgb[soft].astype(np.float32)
    top_f = top_rgba[soft, :3].astype(np.float32)
    pnt_f = paint_rgb[soft].astype(np.float32)
    pred_pnt = np.rint(top_f * af + pnt_f * (1.0 - af))
    pnt_ok = np.abs(pred_pnt - src_f).max(axis=1) <= float(max_diff)
    solved_f = np.clip(np.rint((src_f - top_f * af) / np.maximum(1.0 - af, 1e-4)), 0.0, 255.0)
    pred_sol = np.rint(top_f * af + solved_f * (1.0 - af))
    sol_ok = np.abs(pred_sol - src_f).max(axis=1) <= float(max_diff)
    chosen = np.where(pnt_ok[:, None], pnt_f, solved_f).astype(np.uint8)
    out_rgb[soft] = chosen
    ok[soft] = pnt_ok | sol_ok
    return out_rgb, ok


def hide(source_layers: layerset.LayerSet, layers: layerset.LayerSet,
         *, max_diff: int = REST_MAX_DIFF) -> tuple[layerset.LayerSet, dict]:
    """Guarantee that the rest composite matches `source_layers` within `max_diff` (default <= 1/255).

    Newly added pixels with zero cover above (`trans > 0.996`) are reverted so paint never
    spills into open canvas. Pixels beneath a soft front edge (`0 < cover_alpha < 255`) are
    kept whenever the composite stays within `max_diff`, so the contact strip can hold solid
    paint on both sides without opening a seam when moved.
    """
    out = layers.copy()
    h, w = out.height, out.width
    trans = np.ones((h, w), dtype=np.float64)
    clipped_px = 0
    src_names = set(source_layers.names())

    for la in reversed(out.ordered()):
        if out.rest_patch_carrier(la):
            continue
        src_la = source_layers.get(la.name) if la.name in src_names else None
        if la.visible and la.blend == "normal" and la.role != "shadow":
            if src_la is None:
                newly_added = la.alpha > 0
            elif la.made is not None:
                newly_added = (la.made > 0) & (la.alpha > 0) & np.any(la.rgba != src_la.rgba, axis=2)
            else:
                newly_added = np.zeros((h, w), dtype=bool)
            exposed = newly_added & (trans > 0.996)
            if exposed.any():
                if src_la is None:
                    la.rgba[exposed, 3] = 0
                else:
                    la.rgba[exposed] = src_la.rgba[exposed]
                if la.made is not None:
                    la.made[exposed] = src_la.made[exposed] if src_la is not None and src_la.made is not None else 0
                    la.completed = la.made > 0
                clipped_px += int(exposed.sum())
        if la.visible and la.blend == "normal" and la.opacity > 0.0 and la.role != "shadow":
            trans *= 1.0 - (la.alpha.astype(np.float64) / 255.0) * la.opacity

    def _over(px: np.ndarray, ground: int) -> np.ndarray:
        a = px[..., 3:4].astype(np.float32) / 255.0
        return np.rint(px[..., :3].astype(np.float32) * a + float(ground) * (1.0 - a)).astype(np.uint8)

    before_c = source_layers.composite()
    now_c = out.composite()
    delta = np.maximum(
        cv2.absdiff(now_c, before_c).max(axis=2),
        np.maximum(
            cv2.absdiff(_over(now_c, 0), _over(before_c, 0)).max(axis=2),
            cv2.absdiff(_over(now_c, 255), _over(before_c, 255)).max(axis=2),
        ),
    )
    bad = delta > max_diff
    if bad.any():
        for la in out.ordered():
            if la.name in src_names:
                src_la = source_layers.get(la.name)
                diff_here = bad & np.any(la.rgba != src_la.rgba, axis=2)
                if diff_here.any():
                    la.rgba[diff_here] = src_la.rgba[diff_here]
                    if la.made is not None:
                        la.made[diff_here] = src_la.made[diff_here] if src_la.made is not None else 0
                        la.completed = la.made > 0
            elif (bad & (la.alpha > 0)).any():
                la.rgba[bad, 3] = 0
                if la.made is not None:
                    la.made[bad] = 0
                    la.completed = la.made > 0
                if out.rest_patch_carrier(la):
                    layer_cleanup._rest_patch_box(out, la)
        clipped_px += int(bad.sum())
        now_c = out.composite()
        delta = np.maximum(
            cv2.absdiff(now_c, before_c).max(axis=2),
            np.maximum(
                cv2.absdiff(_over(now_c, 0), _over(before_c, 0)).max(axis=2),
                cv2.absdiff(_over(now_c, 255), _over(before_c, 255)).max(axis=2),
            ),
        )

    max_d = int(delta.max()) if delta.size else 0
    changed = int((delta > 0).sum())
    return out, {
        "rest_max_diff": max_d,
        "changed_px": changed,
        "clipped_px": clipped_px,
        "exact_ok": max_d <= max_diff,
    }


# ---------------------------------------------------------------------------
# Type A (`cover` — rounded stump ~1 limb width inside cover via `draft_join`)
# ---------------------------------------------------------------------------

def apply_cover_candidate(source_layers: layerset.LayerSet, tree: dict, driver: str,
                          *, draft_rgb: np.ndarray | None = None,
                          cutout_alpha: np.ndarray | None = None,
                          candidate_rgba: np.ndarray | None = None,
                          source_rgb: np.ndarray | None = None,
                          parent_name: str | None = None,
                          stump_widths: float = 1.05,
                          step: float = 5.0,
                          candidate_meta: dict | None = None) -> tuple[layerset.LayerSet, dict]:
    """Type A (`cover` — one part covers the other): rounded stump ~1 limb width inside cover.

    1. Aligns & tone-matches `draft_rgb` to `source_rgb` via unchanged `draft_join.join`.
    2. Takes from the cutout ONLY a clean rounded stump extending up to `~stump_widths` limb widths
       (`~2 * part_half`) inside the cover's edge, rounded about the pivot — NOT an entire hand or
       foot that would peek out on the far side of a glove or boot when turned!
    3. For moving front covers (`front=True`, non-straps where `bridge_share < 0.5`), also clips any
       pixel that would show outside the moving cover in any pose of `[lo, hi]`.
    4. Exact at rest (`rest_max_diff <= 1`).
    """
    rows = _tree_rows(tree)
    parts = {r["name"]: r for r in rows}
    row = parts[driver]
    parent_name = parent_name or _seen_carrier(source_layers, parts, row) or row["parent"]
    order_names = [la.name for la in source_layers.ordered()]
    front = order_names.index(driver) > order_names.index(parent_name)
    target_name = parent_name if front else driver
    cover_name = driver if front else parent_name

    h, w = source_layers.height, source_layers.width
    out = source_layers.copy()
    t_la = out.get(target_name)
    src_la = source_layers.get(target_name)
    cov_la = source_layers.get(cover_name)
    cover_mask = cov_la.alpha >= 128
    covered_at_rest = _covered_at_rest_mask(source_layers, target_name)
    # Strip stale pre-existing tucked/made paint hidden inside `covered_at_rest` before building
    # the new model-painted stump so old rounds-tuck bleed never leaks past the cover rim.
    stale_tuck = covered_at_rest & (src_la.made > 0) if src_la.made is not None else np.zeros((h, w), dtype=bool)
    if stale_tuck.any():
        t_la.rgba[stale_tuck] = 0
        if t_la.made is not None:
            t_la.made[stale_tuck] = 0
            t_la.completed = t_la.made > 0
    vis = (src_la.alpha >= 128) & (~stale_tuck)

    pin = row["joint"]
    pivot = np.array([float(pin["x"]), float(pin["y"])], dtype=np.float64)
    half_hint = float(pin.get("half") or 32.0)
    lo, hi = map(float, row["motion"]["range"])
    angles = _motion_angles(lo, hi, step=step)
    limb_axis, meas_half = _limb_axis_and_width(vis, pivot, half_hint)
    part_half = max(4.0, min(meas_half, 1.35 * half_hint) if half_hint > 0 else meas_half)
    limb_width = 2.0 * part_half

    if candidate_rgba is not None:
        cand = np.asarray(candidate_rgba, dtype=np.uint8)
        if cand.shape != (h, w, 4):
            raise ValueError(f"candidate_rgba shape {cand.shape} != {(h, w, 4)}")
        if cutout_alpha is None:
            cutout_alpha = cand[..., 3]
        if draft_rgb is None:
            draft_rgb = cand[..., :3]
    if draft_rgb is None or cutout_alpha is None:
        raise ValueError("apply_cover_candidate requires draft_rgb + cutout_alpha (or candidate_rgba)")

    draft_u8 = np.asarray(draft_rgb, dtype=np.uint8)
    if draft_u8.ndim == 3 and draft_u8.shape[2] == 4:
        draft_u8 = draft_u8[..., :3]
    if draft_u8.shape != (h, w, 3):
        draft_u8 = np.asarray(Image.fromarray(draft_u8).resize((w, h), Image.Resampling.LANCZOS))
    alpha_u8 = np.asarray(cutout_alpha, dtype=np.uint8)
    if alpha_u8.shape != (h, w):
        alpha_u8 = np.asarray(Image.fromarray(alpha_u8).resize((w, h), Image.Resampling.LANCZOS))

    join_facts = {}
    if source_rgb is not None:
        src_u8 = np.asarray(source_rgb, dtype=np.uint8)
        if src_u8.ndim == 3 and src_u8.shape[2] == 4:
            src_u8 = src_u8[..., :3]
        if src_u8.shape != (h, w, 3):
            src_u8 = np.asarray(Image.fromarray(src_u8).resize((w, h), Image.Resampling.LANCZOS))
        seam_pad = max(4, round(0.08 * limb_width))
        protect = vis & ~ndimage.binary_dilation(cover_mask, iterations=seam_pad)
        try:
            j_pil, m_pil, sw_pil, join_facts = draft_join.join(
                Image.fromarray(src_u8, "RGB"),
                Image.fromarray(draft_u8, "RGB"),
                exclude=cover_mask,
                protect=protect if protect.any() else None,
            )
            joined_rgb = np.asarray(j_pil.convert("RGB"), dtype=np.uint8)
            matched_rgb = np.asarray(m_pil.convert("RGB"), dtype=np.uint8)
            sw_u8 = np.asarray(sw_pil.convert("L"), dtype=np.uint8)
            paint_rgb = np.where((sw_u8 < 200)[..., None], joined_rgb, matched_rgb)
        except (ValueError, RuntimeError, cv2.error) as exc:
            join_facts = {"warning": f"The cover draft could not be aligned: {exc}"}
            paint_rgb = draft_u8.copy()
    else:
        paint_rgb = draft_u8.copy()

    # Build rounded stump mask: up to ~1 limb width inside cover's edge, rounded about the pivot,
    # plus any flanked bridge strip (e.g. a scarf or strap crossing a wider coat). All seam widths
    # scale directly with `part_half` (no fixed 48 px floor, no 45% special-case bypass).
    bridge = _behind(vis, cover_mask) if (front and vis.any() and cover_mask.any()) else np.zeros((h, w), dtype=bool)
    seam_d = _part_px(0.12, part_half, lo=2)
    gap_d = _part_px(0.06, part_half, lo=1)
    trim_d = _part_px(0.03, part_half, lo=1)
    bleed_r = _part_px(0.09, part_half, lo=1)

    cover_any = cov_la.alpha > 0
    dist_vis = ndimage.distance_transform_edt(~vis)
    # The two meet only where the limb is seen beside its cover. Paint it already has beneath the cover may end where the
    # cover ends or a thread past it, and beyond that line lies the ground, not a seam.
    shown = vis & ~covered_at_rest
    limb = ndimage.binary_opening(shown, iterations=seam_d)
    if limb.any():
        shown &= ndimage.binary_dilation(limb, iterations=seam_d)
    elif not shown.any():
        shown = vis
    soft_band = cover_any & (~covered_at_rest) & (src_la.alpha < 255)
    seam_strip = soft_band & ndimage.binary_dilation(shown, iterations=seam_d)
    # A cover edge softer than that would leave the stump cut off from the limb: span the band where it is that wide.
    if vis.any() and covered_at_rest.any():
        across = dist_vis + ndimage.distance_transform_edt(~covered_at_rest)
        near = soft_band & (dist_vis <= limb_width)
        gap = float(across[near].min()) if near.any() else 0.0
        if seam_d < gap <= limb_width:
            seam_strip |= near & (across <= gap + seam_d)
    # Bridge any unowned narrow seam crack sitting strictly between `vis` and `cover_mask`
    # (for example where the drawing's ink outline fell into a gap between the two masks):
    # put the drawing's line on `cover_name` on top AND bridge `target_name` underneath (`rest_max = 0`).
    piv_zone = capsule((h, w), pivot + 0.5, pivot + 0.5, 2.2 * part_half)
    seam_gap = (~vis) & (~cover_mask) & ndimage.binary_dilation(shown, iterations=gap_d) & ndimage.binary_dilation(cover_mask, iterations=gap_d) & piv_zone
    if seam_gap.any():
        cov_out = out.get(cover_name)
        src_comp_rgba = source_layers.composite()
        cov_out.rgba[seam_gap, :3] = src_comp_rgba[seam_gap, :3]
        cov_out.rgba[seam_gap, 3] = 255
        cover_mask = cover_mask | seam_gap
        covered_at_rest = covered_at_rest | seam_gap
    cover_space_all = covered_at_rest | seam_strip

    stump_reach = float(stump_widths) * limb_width
    seam_touch = cover_space_all & ~vis & ndimage.binary_dilation(vis, iterations=seam_d)
    stump_zone = (dist_vis <= stump_reach) & cover_space_all & ~vis
    piv_cap = capsule((h, w), pivot + 0.5, pivot + 0.5, max(part_half * 1.12, 0.52 * stump_reach))
    inward_dir = -limb_axis
    if seam_touch.any():
        sy, sx = np.nonzero(seam_touch)
        seam_c = np.array([float(np.median(sx)), float(np.median(sy))], dtype=np.float64)
        to_piv = pivot - seam_c
        if float(np.linalg.norm(to_piv)) >= max(1.0, 0.06 * part_half):
            d_piv = to_piv / float(np.linalg.norm(to_piv))
            if float(np.dot(d_piv, inward_dir)) >= 0.25:
                inward_dir = 0.5 * inward_dir + 0.5 * d_piv
                inward_dir /= max(1e-6, float(np.linalg.norm(inward_dir)))
        end_pt = seam_c + inward_dir * max(float(np.linalg.norm(to_piv)), 0.85 * stump_reach)
        stump_cap = capsule((h, w), seam_c + 0.5, end_pt + 0.5, max(part_half * 1.12, 0.5 * limb_width))
        stump_zone &= (stump_cap | piv_cap)
    else:
        end_pt = pivot + inward_dir * (0.85 * stump_reach)
        stump_cap = capsule((h, w), pivot + 0.5, end_pt + 0.5, max(part_half * 1.12, 0.5 * limb_width))
        stump_zone &= (stump_cap | piv_cap)

    if bridge.any():
        stump_zone |= (bridge & cover_space_all & ~vis)

    # Pose-protrusion clip in BOTH directions (`front` moving cover AND `not front` stationary cover):
    # never let a hidden stump pixel poke out through the side or far wall of the cover at any angle!
    roi = _joint_window(source_layers, tree, driver, parent_name, pivot, part_half, angles, front=front)
    x0, y0, x1, y1 = roi
    rw, rh = x1 - x0, y1 - y0
    sl = (slice(y0, y1), slice(x0, x1))
    T_to = np.array([[1.0, 0.0, float(x0)], [0.0, 1.0, float(y0)], [0.0, 0.0, 1.0]])
    T_fr = np.array([[1.0, 0.0, -float(x0)], [0.0, 1.0, -float(y0)], [0.0, 0.0, 1.0]])
    c_own_w = cover_mask[sl]
    t_own_w = vis[sl]
    piv_w = pivot - np.array([float(x0), float(y0)], dtype=np.float64)
    piv_cap_w = capsule((rh, rw), piv_w + 0.5, piv_w + 0.5, part_half) & (c_own_w | t_own_w)
    close_r = _part_px(0.16, part_half, lo=1)
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_r + 1,) * 2)
    safe_w = stump_zone[sl].copy()
    bridge_w = bridge[sl]
    for ang in angles:
        if abs(ang) < 1e-6:
            continue
        M_roi = T_fr @ layer_motion.matrix(tree, driver, {driver: float(ang)}) @ T_to
        if front:
            c_rot = cv2.warpPerspective(c_own_w.astype(np.uint8), M_roi, (rw, rh), flags=cv2.INTER_NEAREST) > 0
            pose_solid = (c_rot | t_own_w).astype(np.uint8)
            pose_closed = cv2.morphologyEx(pose_solid, cv2.MORPH_CLOSE, close_k) > 0
            safe_w &= (ndimage.binary_fill_holes(pose_closed | (pose_solid > 0)) | piv_cap_w | bridge_w)
        else:
            M_inv = np.linalg.inv(M_roi)
            d_rot = cv2.warpPerspective(t_own_w.astype(np.uint8), M_roi, (rw, rh), flags=cv2.INTER_NEAREST) > 0
            c_inner = ndimage.binary_erosion(c_own_w, iterations=trim_d, border_value=1)
            pose_solid = (c_inner | d_rot).astype(np.uint8)
            pose_closed = cv2.morphologyEx(pose_solid, cv2.MORPH_CLOSE, close_k) > 0
            allowed_pose = ndimage.binary_fill_holes(pose_closed | (pose_solid > 0)) | piv_cap_w
            allowed_rest = cv2.warpPerspective(allowed_pose.astype(np.uint8), M_inv, (rw, rh), flags=cv2.INTER_NEAREST) > 0
            safe_w &= (allowed_rest | seam_strip[sl] | seam_touch[sl])
    stump_zone_full = np.zeros((h, w), dtype=bool)
    stump_zone_full[sl] = safe_w
    stump_zone = stump_zone_full | seam_strip

    # Keep only cutout components connected to the visible part inside the rounded stump
    cand_solid = ((alpha_u8 >= 128) & stump_zone) | ((seam_strip | seam_gap) & ndimage.binary_dilation(vis, iterations=max(1, seam_d)))
    kept_alpha = np.zeros((h, w), dtype=np.uint8)
    if cand_solid.any() and vis.any():
        n_cc, lab_cc = cv2.connectedComponents(cand_solid.astype(np.uint8), connectivity=8)
        touch_r = _part_px(0.16, part_half, lo=2)
        touch = np.unique(lab_cc[ndimage.binary_dilation(vis, iterations=touch_r) & cand_solid])
        touch = touch[touch > 0]
        if len(touch):
            kept_solid = np.isin(lab_cc, touch)
            # Trim thin outer background fringe on the hidden stump (never at the visible seam `vis`, `seam_strip`, or `seam_gap`)
            near_vis = ndimage.binary_dilation(vis, iterations=seam_d) | seam_strip | seam_gap
            trimmed = (ndimage.binary_erosion(kept_solid | vis, iterations=trim_d) & kept_solid) | (kept_solid & near_vis)
            if trimmed.any():
                kept_solid = trimmed
            soft_rim = ndimage.binary_dilation(kept_solid, iterations=trim_d) & stump_zone
            kept_alpha[soft_rim] = alpha_u8[soft_rim]
            kept_alpha[kept_solid & (seam_strip | seam_gap)] = 255
            tip_band = max(1.0, 0.12 * stump_reach)
            tip_soft = np.clip((stump_reach - dist_vis) / tip_band, 0.0, 1.0)
            tip_soft = np.where(near_vis, 1.0, tip_soft)
            kept_alpha = np.clip(np.rint(kept_alpha.astype(np.float32) * tip_soft), 0, 255).astype(np.uint8)
            # Replace faint fringe colours along the hidden outer rim with clean interior stump colours
            rim_only = (kept_alpha > 0) & ~kept_solid & ~near_vis
            if rim_only.any() and kept_solid.any():
                _, idx_near = ndimage.distance_transform_edt(~kept_solid, return_indices=True)
                paint_rgb = paint_rgb.copy()
                paint_rgb[rim_only] = paint_rgb[idx_near[0][rim_only], idx_near[1][rim_only]]

    write_m = kept_alpha > 0
    if write_m.any():
        # Solve exact rest-matching underlying colour on the soft contact strip (`0 < cover_alpha < 255`)
        # so the seam strip stays solid (`alpha=255`) with the drawing's line and `rest_max <= 1`.
        seam_write = write_m & seam_strip
        if seam_write.any():
            src_comp_rgb = source_layers.composite()[..., :3]
            solved_rgb, solved_ok = _solve_under_soft_edge(src_comp_rgb, cov_la.rgba, paint_rgb, seam_write)
            paint_rgb = paint_rgb.copy()
            paint_rgb[seam_write & solved_ok] = solved_rgb[seam_write & solved_ok]
            kept_alpha[seam_write & solved_ok] = 255
            kept_alpha[seam_write & ~solved_ok] = 0
            write_m = kept_alpha > 0
        t_la.rgba[write_m, :3] = paint_rgb[write_m]
        t_la.rgba[write_m, 3] = kept_alpha[write_m]

    bled = layerset.bleed_colour(t_la.rgba, radius=bleed_r)
    zero_a = t_la.rgba[..., 3] == 0
    t_la.rgba[zero_a, :3] = bled[zero_a, :3]

    meta = dict(candidate_meta or {})
    if write_m.any():
        _record_made(t_la, write_m, {
            "way": meta.get("way", "redraw"),
            "engine": meta.get("engine", "layer_fill_shared+draft_join"),
            "seed": meta.get("seed"),
            "from": "cover_stump",
            "why": f"rounded stump under {cover_name} for {driver}",
        })

    hidden, hide_rep = hide(source_layers, out, max_diff=REST_MAX_DIFF)
    reach_px = float(dist_vis[write_m].max()) if write_m.any() else 0.0
    cover_space = covered_at_rest & ~vis
    cover_max_depth = float(dist_vis[cover_space].max()) if cover_space.any() else 0.0
    required_reach = min(cover_max_depth, limb_width)
    return hidden, {
        "joint_kind": "cover",
        "target_layer": target_name,
        "painted_px": int(write_m.sum()),
        "reach_px": round(reach_px, 1),
        "limb_width_px": round(limb_width, 1),
        "required_reach_px": round(required_reach, 1),
        "reach_ok": (required_reach <= 1.0) or (reach_px >= 0.75 * required_reach),
        "part_half": round(float(part_half), 2),
        "draft_join_fits": join_facts.get("fits") if join_facts else None,
        **({"warning": join_facts["warning"]} if join_facts.get("warning") else {}),
        "rest_max_diff": hide_rep["rest_max_diff"],
        "exact_ok": hide_rep["exact_ok"],
        **meta,
    }


# ---------------------------------------------------------------------------
# Type B (`divided` — rig-artist round cap using source pixels)
# ---------------------------------------------------------------------------

def apply_divided_surface(source_layers: layerset.LayerSet, tree: dict, driver: str,
                          *, parent_name: str | None = None,
                          opening_rgba: np.ndarray | None = None,
                          step: float = 5.0,
                          candidate_meta: dict | None = None) -> tuple[layerset.LayerSet, dict]:
    """Type B (`divided` — one continuous surface divided at a pivot): rig-artist round cap.

    Both parts keep the joint using the SOURCE's own pixels (zero model paint needed):
    - When `front` moves, `front` ends in a softly feathered round cap about the pivot.
    - `back` keeps the source's own pixels under the round cap and along the swept contact seam
      hidden under `front` at rest (`rest_max_diff <= 1`).
    - When `opening_rgba` is supplied, adds the dedicated opening layer behind both parts.
    """
    rows = _tree_rows(tree)
    parts = {r["name"]: r for r in rows}
    row = parts[driver]
    parent_name = parent_name or _seen_carrier(source_layers, parts, row) or row["parent"]

    order_names = [la.name for la in source_layers.ordered()]
    front_moves = order_names.index(driver) > order_names.index(parent_name)
    front_name = driver if front_moves else parent_name
    back_name = parent_name if front_moves else driver

    h, w = source_layers.height, source_layers.width
    out = source_layers.copy()
    front_la = out.get(front_name)
    back_la = out.get(back_name)
    front_own = source_layers.get(front_name).alpha >= 128
    back_own = source_layers.get(back_name).alpha >= 128
    source_comp = source_layers.composite()
    covered_back = _covered_at_rest_mask(source_layers, back_name)

    pin = row["joint"]
    pivot = np.array([float(pin["x"]), float(pin["y"])], dtype=np.float64)
    half_hint = float(pin.get("half") or 32.0)
    lo, hi = map(float, row["motion"]["range"])
    if abs(lo) < 1e-6 and abs(hi) < 1e-6:
        return source_layers.copy(), {
            "joint_kind": "divided",
            "target_layer": back_name,
            "front_layer": front_name,
            "r_cap": 0.0,
            "front_cap_px": 0,
            "back_source_px": 0,
            "painted_px": 0,
            "model_px": 0,
            "opening_px": 0,
            "part_half": round(float(half_hint), 2),
            "rest_max_diff": 0,
            "exact_ok": True,
            **(candidate_meta or {}),
        }
    angles = _motion_angles(lo, hi, step=step)

    _, meas_half = _limb_axis_and_width(front_own if front_moves else back_own, pivot, half_hint)
    part_half = max(2.0, min(meas_half, 1.35 * half_hint) if half_hint > 0 else meas_half)
    seam_d = _part_px(0.12, part_half, lo=2)
    gap_d = _part_px(0.06, part_half, lo=1)
    bleed_r = _part_px(0.09, part_half, lo=1)
    feather_px = max(1.5, 0.12 * part_half)

    roi = _joint_window(source_layers, tree, driver, parent_name, pivot, part_half, angles, front=front_moves)
    x0, y0, x1, y1 = roi
    rw, rh = x1 - x0, y1 - y0
    piv_w = pivot - np.array([float(x0), float(y0)], dtype=np.float64)
    sl = (slice(y0, y1), slice(x0, x1))

    f_own_w = front_own[sl]
    b_own_w = back_own[sl]
    u_rest_w = f_own_w | b_own_w
    cov_b_w = covered_back[sl]

    edt_u = ndimage.distance_transform_edt(np.pad(u_rest_w, 1))[1:-1, 1:-1]
    px_w = int(np.clip(round(piv_w[0]), 0, rw - 1))
    py_w = int(np.clip(round(piv_w[1]), 0, rh - 1))
    r_ins = float(edt_u[py_w, px_w])
    r_cap = max(2.0, min(1.12 * part_half, half_hint if half_hint > 0 else 1.12 * part_half, max(2.0, r_ins, 0.78 * part_half)))
    cap_disk_w = capsule((rh, rw), piv_w + 0.5, piv_w + 0.5, r_cap) & u_rest_w
    joint_nbhd = capsule((rh, rw), piv_w + 0.5, piv_w + 0.5, max(1.85 * part_half, 1.9 * r_cap))
    seam_b = b_own_w & ndimage.binary_dilation(f_own_w, iterations=gap_d)
    seam_f = f_own_w & ndimage.binary_dilation(b_own_w, iterations=gap_d)

    # 1. Paint the contact seam strip + smooth feathered shoulder lip onto `front` when `front` moves,
    #    hardening any soft-alpha pixels where `front` meets `back` so no scalloped/ragged edge appears!
    f_rgba = front_la.rgba[sl]
    src_w = source_comp[sl]
    lip_r = _part_px(0.14, part_half, lo=1)
    seam_lip_w = ndimage.binary_dilation(seam_f & joint_nbhd, iterations=lip_r) & b_own_w & joint_nbhd
    front_add_w = ((cap_disk_w | seam_lip_w) & b_own_w & (~f_own_w)) if front_moves else np.zeros((rh, rw), dtype=bool)
    front_seam_soft = (f_rgba[..., 3] > 0) & (f_rgba[..., 3] < 255) & b_own_w & joint_nbhd
    if front_seam_soft.any():
        f_rgba[front_seam_soft, :3] = src_w[front_seam_soft, :3]
        f_rgba[front_seam_soft, 3] = 255
    front_add_px = int(front_add_w.sum()) + int(front_seam_soft.sum())
    if front_add_w.any():
        dist_from_front = ndimage.distance_transform_edt(~f_own_w)
        outer_rim = ndimage.distance_transform_edt((cap_disk_w | seam_lip_w) & u_rest_w)
        feather_a = np.clip(outer_rim / feather_px, 0.0, 1.0)
        feather_a = feather_a * feather_a * (3.0 - 2.0 * feather_a)
        feather_a = np.where(dist_from_front <= max(1.0, 0.75 * feather_px), 1.0, feather_a)
        f_rgba[front_add_w, :3] = src_w[front_add_w, :3]
        f_rgba[front_add_w, 3] = np.clip(np.rint(feather_a[front_add_w] * 255.0), 1, 255).astype(np.uint8)

    T_to = np.array([[1.0, 0.0, float(x0)], [0.0, 1.0, float(y0)], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_fr = np.array([[1.0, 0.0, -float(x0)], [0.0, 1.0, -float(y0)], [0.0, 0.0, 1.0]], dtype=np.float64)
    reserve = _part_px(0.14, r_cap, lo=1)
    close_r = _part_px(0.16, part_half, lo=1)
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_r + 1,) * 2)

    seam_band_w = ndimage.binary_dilation((seam_f | seam_b) & joint_nbhd, iterations=max(reserve, _part_px(0.85, part_half, lo=2))) & joint_nbhd
    # Include the soft-alpha contact strip under `front` (`front_alpha > 0`) on `back` as well!
    f_any_w = f_rgba[..., 3] > 0
    b_rgba = back_la.rgba[sl]
    back_seam_soft_w = f_any_w & (~cov_b_w) & (b_rgba[..., 3] < 255) & ndimage.binary_dilation(b_own_w, iterations=seam_d) & joint_nbhd
    cov_b_full = cov_b_w | back_seam_soft_w

    if front_moves:
        back_need_w = (cap_disk_w & f_own_w & cov_b_full & ~b_own_w) | back_seam_soft_w
        uncov_w = np.zeros((rh, rw), dtype=bool)
        for ang in angles:
            if abs(ang) < 1e-6:
                continue
            M_roi = T_fr @ layer_motion.matrix(tree, driver, {driver: float(ang)}) @ T_to
            f_rot = cv2.warpPerspective(f_own_w.astype(np.uint8), M_roi, (rw, rh), flags=cv2.INTER_NEAREST) > 0
            pose_solid = (f_rot | b_own_w).astype(np.uint8)
            pose_closed = cv2.morphologyEx(pose_solid, cv2.MORPH_CLOSE, close_k) > 0
            allowed_ang = ndimage.binary_fill_holes(pose_closed | (pose_solid > 0) | cap_disk_w)
            uncov_w |= (f_own_w & ~f_rot & allowed_ang)
        back_need_w |= (ndimage.binary_dilation(uncov_w, iterations=reserve) & f_own_w & cov_b_full & seam_band_w & ~b_own_w)
        for ang in angles:
            if abs(ang) < 1e-6:
                continue
            M_roi = T_fr @ layer_motion.matrix(tree, driver, {driver: float(ang)}) @ T_to
            f_rot = cv2.warpPerspective(f_own_w.astype(np.uint8), M_roi, (rw, rh), flags=cv2.INTER_NEAREST) > 0
            pose_solid = (f_rot | b_own_w).astype(np.uint8)
            pose_closed = cv2.morphologyEx(pose_solid, cv2.MORPH_CLOSE, close_k) > 0
            back_need_w &= (ndimage.binary_fill_holes(pose_closed | (pose_solid > 0) | cap_disk_w) | back_seam_soft_w)
    else:
        cand_b = ((cap_disk_w | seam_band_w) & f_own_w & cov_b_full & ~b_own_w) | back_seam_soft_w
        safe_b = cand_b.copy()
        emerged_b = np.zeros((rh, rw), dtype=bool)
        for ang in angles:
            if abs(ang) < 1e-6:
                continue
            M_roi = T_fr @ layer_motion.matrix(tree, driver, {driver: float(ang)}) @ T_to
            M_inv = np.linalg.inv(M_roi)
            b_rot = cv2.warpPerspective(b_own_w.astype(np.uint8), M_roi, (rw, rh), flags=cv2.INTER_NEAREST) > 0
            pose_solid = (f_own_w | b_rot).astype(np.uint8)
            pose_closed = cv2.morphologyEx(pose_solid, cv2.MORPH_CLOSE, close_k) > 0
            allowed_pose = ndimage.binary_fill_holes(pose_closed | (pose_solid > 0) | cap_disk_w)
            allowed_pose = ndimage.binary_erosion(allowed_pose, iterations=1, border_value=1)
            safe_b &= ((cv2.warpPerspective(allowed_pose.astype(np.uint8), M_inv, (rw, rh), flags=cv2.INTER_NEAREST) > 0) | back_seam_soft_w)
            emerged_b |= (cv2.warpPerspective((~f_own_w).astype(np.uint8), M_inv, (rw, rh), flags=cv2.INTER_NEAREST) > 0)
        back_need_w = (ndimage.binary_dilation(safe_b & emerged_b, iterations=reserve) & safe_b) | (cap_disk_w & safe_b) | (back_seam_soft_w & safe_b)

    back_source_px = int(back_need_w.sum())
    if back_source_px > 0:
        solved_b_rgb, solved_b_ok = _solve_under_soft_edge(src_w[..., :3], f_rgba, src_w[..., :3], back_need_w)
        write_b = back_need_w & solved_b_ok
        b_rgba[write_b, :3] = solved_b_rgb[write_b]
        b_rgba[write_b, 3] = 255
        back_need_w = write_b
        back_source_px = int(write_b.sum())

    for la in (front_la, back_la):
        bled = layerset.bleed_colour(la.rgba, radius=bleed_r)
        z0 = la.rgba[..., 3] == 0
        la.rgba[z0, :3] = bled[z0, :3]

    made_back = np.zeros((h, w), dtype=bool)
    made_back[sl] = back_need_w
    if made_back.any():
        _record_made(back_la, made_back, {
            "way": "source_cap",
            "engine": "divided_surface",
            "from": "divided_round_cap",
            "why": f"rig round cap & source overlap behind {front_name} for {driver}",
        })

    opening_px = 0
    if opening_rgba is not None:
        out, op_rep = apply_opening_layer(
            source_layers, out, tree, driver, opening_rgba=opening_rgba, parent_name=parent_name,
        )
        opening_px = op_rep["opening_px"]

    hidden, hide_rep = hide(source_layers, out, max_diff=REST_MAX_DIFF)
    return hidden, {
        "joint_kind": "divided",
        "target_layer": back_name,
        "front_layer": front_name,
        "r_cap": round(float(r_cap), 2),
        "front_cap_px": front_add_px,
        "back_source_px": back_source_px,
        "painted_px": back_source_px,
        "model_px": 0,
        "opening_px": opening_px,
        "part_half": round(float(part_half), 2),
        "rest_max_diff": hide_rep["rest_max_diff"],
        "exact_ok": hide_rep["exact_ok"],
        **(candidate_meta or {}),
    }


# ---------------------------------------------------------------------------
# Cause 4: Dedicated Opening Layer Behind Both Parts (mouth, chest, bag)
# ---------------------------------------------------------------------------

def apply_opening_layer(source_layers: layerset.LayerSet, layers: layerset.LayerSet,
                        tree: dict, driver: str, *, opening_rgba: np.ndarray | None = None,
                        opening_rgb: np.ndarray | None = None,
                        opening_mask: np.ndarray | None = None,
                        parent_name: str | None = None) -> tuple[layerset.LayerSet, dict]:
    """Place an opening interior (dark mouth/throat, chest box interior, bag inside) as its own
    layer behind BOTH `driver` and `parent_name`, hidden at rest behind closed parts or matching
    existing rest opening pixels (`rest_max_diff <= 1`)."""
    rows = _tree_rows(tree)
    parts = {r["name"]: r for r in rows}
    row = parts[driver]
    parent_name = parent_name or _seen_carrier(source_layers, parts, row) or row["parent"]

    out = layers.copy()
    h, w = out.height, out.width
    d_la = out.get(driver)
    p_la = out.get(parent_name)
    union_rest = (source_layers.get(driver).alpha >= 128) | (source_layers.get(parent_name).alpha >= 128)

    if opening_rgba is not None:
        op = np.asarray(opening_rgba, dtype=np.uint8).copy()
        if op.shape != (h, w, 4):
            raise ValueError(f"opening_rgba shape {op.shape} != {(h, w, 4)}")
    elif opening_rgb is not None and opening_mask is not None:
        rgb = np.asarray(opening_rgb, dtype=np.uint8)
        if rgb.ndim == 3 and rgb.shape[2] == 4:
            rgb = rgb[..., :3]
        if rgb.shape != (h, w, 3):
            rgb = np.asarray(Image.fromarray(rgb).resize((w, h), Image.Resampling.LANCZOS))
        msk = np.asarray(opening_mask)
        a_u8 = (msk.astype(np.uint8) * 255) if msk.dtype == bool else np.clip(msk, 0, 255).astype(np.uint8)
        op = np.dstack([rgb, a_u8])
    else:
        raise ValueError("apply_opening_layer requires opening_rgba or opening_rgb + opening_mask")

    # Keep opening strictly behind the combined silhouette or already-open cavity so rest stays exact
    # (hide() enforces exact rest <= 1/255 automatically!)
    op_mask = op[..., 3] > 0
    opening_px = int(op_mask.sum())
    op_name = f"{driver}_opening"
    if opening_px > 0:
        min_z = min(d_la.z, p_la.z) - 0.1
        if op_name in out.names():
            out.get(op_name).rgba = op
        else:
            op_la = out.add(op_name, op, z=min_z, role="part")
            _record_made(op_la, op_mask & union_rest, {
                "way": "redraw",
                "engine": "joint_opening",
                "from": f"opening:{driver}",
                "why": f"opening interior behind {driver} and {parent_name}",
            })
    hidden, hide_rep = hide(source_layers, out, max_diff=REST_MAX_DIFF)
    return hidden, {
        "layer": op_name,
        "opening_px": int((hidden.get(op_name).alpha > 0).sum()) if op_name in hidden.names() else 0,
        "rest_max_diff": hide_rep["rest_max_diff"],
        "exact_ok": hide_rep["exact_ok"],
    }


# ---------------------------------------------------------------------------
# Notes-only Audit (measures & reports notes; NEVER refuses or chooses!)
# ---------------------------------------------------------------------------

def _format_holds_text(safe_lo: float, safe_hi: float) -> str:
    left_deg = int(round(abs(min(0.0, float(safe_lo)))))
    right_deg = int(round(max(0.0, float(safe_hi))))
    return f"turns {left_deg} degrees to the left, {right_deg} to the right"


def audit(source_layers: layerset.LayerSet, layers: layerset.LayerSet, tree: dict,
          driver: str, *, step: float = 5.0, parent_name: str | None = None,
          joint_kind: str | None = None) -> dict:
    """Measure joint notes over `[lo, hi]` every `step` degrees (white/black/magenta/grey).

    Returns plain factual notes (rest difference, straight-cut check on base outlines,
    observed gap/spill counts, holding-angle note) and NEVER refuses or discards a result.
    """
    rows = _tree_rows(tree)
    parts = {r["name"]: r for r in rows}
    row = parts[driver]
    parent_name = parent_name or _seen_carrier(layers, parts, row) or row["parent"]
    pin = row["joint"]
    pivot_full = np.array([float(pin["x"]), float(pin["y"])], dtype=np.float64)
    half = float(pin.get("half") or 32.0)
    lo, hi = map(float, row["motion"]["range"])
    angles = _motion_angles(lo, hi, step=step)

    jk = joint_kind or classify_joint_kind(source_layers, tree, driver, parent_name=parent_name)["kind"]
    rest_max = int(layer_cleanup.rest_error(layers, source_layers)["max"])

    order_names = [la.name for la in source_layers.ordered()]
    front = order_names.index(driver) > order_names.index(parent_name)
    target_name = parent_name if front else driver
    cover_name = driver if front else parent_name

    # Straight-cut outline check on both source parts
    p_src = source_layers.get(parent_name).alpha >= 128
    c_src = source_layers.get(driver).alpha >= 128
    seam_r = _part_px(0.08, half, lo=1)
    contact_seam = (
        (p_src & ndimage.binary_dilation(c_src, iterations=seam_r))
        | (c_src & ndimage.binary_dilation(p_src, iterations=seam_r))
    )
    sc_driver = check_straight_cuts(c_src, contact_seam=contact_seam, half=half)
    sc_parent = check_straight_cuts(p_src, contact_seam=contact_seam, half=half)

    roi = _joint_window(source_layers, tree, driver, parent_name, pivot_full, half, angles, front=front)
    x0, y0, x1, y1 = roi
    rw, rh = x1 - x0, y1 - y0
    pivot = pivot_full - np.array([float(x0), float(y0)], dtype=np.float64)
    T_to = np.array([[1.0, 0.0, float(x0)], [0.0, 1.0, float(y0)], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_fr = np.array([[1.0, 0.0, -float(x0)], [0.0, 1.0, -float(y0)], [0.0, 0.0, 1.0]], dtype=np.float64)

    pair_names = {driver, parent_name}
    for la in layers.ordered():
        if la.name not in pair_names and any(way.get("from") == f"opening:{driver}" for way in la.ways):
            pair_names.add(la.name)

    rest_pair = render_pose(source_layers, tree, {}, names={driver, parent_name}, box=roi)
    p0 = render_pose(source_layers, tree, {}, names={parent_name}, box=roi)[..., 3] >= 128
    c0 = render_pose(source_layers, tree, {}, names={driver}, box=roi)[..., 3] >= 128
    rest_solid = rest_pair[..., 3] >= 128
    outer_dist = ndimage.distance_transform_edt(np.pad(rest_solid, 1))[1:-1, 1:-1]
    attach = capsule((rh, rw), pivot + 0.5, pivot + 0.5, max(2.0, 1.25 * half))
    exp_r = _part_px(0.06, half, lo=1)
    min_outer = max(1.0, 0.12 * half)
    seam_p = (p0 & ndimage.binary_dilation(c0, iterations=exp_r) & attach) & (outer_dist >= min_outer)
    seam_c = (c0 & ndimage.binary_dilation(p0, iterations=exp_r) & attach) & (outer_dist >= min_outer)
    exterior_air_rest = ~ndimage.binary_fill_holes(rest_solid)
    close_r = _part_px(0.16, half, lo=1)
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_r + 1,) * 2)
    r_hinge = max(0.0, min(float(outer_dist[int(np.clip(round(pivot[1]), 0, rh - 1)), int(np.clip(round(pivot[0]), 0, rw - 1))]), half))
    hinge_disk = capsule((rh, rw), pivot + 0.5, pivot + 0.5, r_hinge) if r_hinge >= max(1.0, 0.08 * half) else np.zeros((rh, rw), dtype=bool)
    min_gap_area = max(1, int(round(0.006 * half * half)))
    touch_r = _part_px(0.12, half, lo=2)

    worst_gap, worst_spill, worst_angle = 0, 0, 0.0
    poses = []
    pose_ok: dict[float, bool] = {}

    for ang in angles:
        vals = {driver: float(ang)}
        pa = render_pose(layers, tree, vals, names={parent_name}, box=roi)[..., 3] >= 128
        ca = render_pose(layers, tree, vals, names={driver}, box=roi)[..., 3] >= 128
        pair = render_pose(layers, tree, vals, names=pair_names, box=roi)
        u = pa | ca
        sealed = cv2.morphologyEx(u.astype(np.uint8), cv2.MORPH_CLOSE, close_k) > 0
        if abs(ang) < 1e-6:
            gap_px = 0
            spill_px = 0
        else:
            M_roi = T_fr @ layer_motion.matrix(tree, driver, vals) @ T_to
            scr = cv2.warpPerspective(seam_c.astype(np.uint8), M_roi, (rw, rh), flags=cv2.INTER_NEAREST) > 0
            ext_rot = cv2.warpPerspective(exterior_air_rest.astype(np.uint8), M_roi, (rw, rh), flags=cv2.INTER_NEAREST, borderValue=1) > 0
            ext_air = exterior_air_rest & ext_rot
            exp_p = seam_p & ~ndimage.binary_dilation(ca, iterations=exp_r)
            exp_c = scr & ~ndimage.binary_dilation(pa, iterations=exp_r)
            if exp_p.any() and exp_c.any():
                sr = max(close_r, _part_px(0.24, half, lo=1))
                slit = sealed & ~u & ~ext_air & (ndimage.distance_transform_edt(~exp_p) <= sr) & (ndimage.distance_transform_edt(~exp_c) <= sr)
            else:
                slit = np.zeros((rh, rw), dtype=bool)
            hole = ndimage.binary_fill_holes(u) & ~u & ~ext_air & ~exterior_air_rest
            gap_m = (slit | hole) & (pair[..., 3] < 200)
            gap_px = int(gap_m.sum()) if int(gap_m.sum()) > min_gap_area else 0

            if jk == "cover":
                t_vis = source_layers.get(target_name).alpha[y0:y1, x0:x1] >= 128
                t_cur = layers.get(target_name).alpha[y0:y1, x0:x1] >= 128
                if t_vis.any() and t_cur.any():
                    _, lab_cc = cv2.connectedComponents(t_cur.astype(np.uint8), connectivity=8)
                    touch = np.unique(lab_cc[ndimage.binary_dilation(t_vis, iterations=touch_r) & t_cur])
                    spill_px = int((t_cur & ~np.isin(lab_cc, touch[touch > 0]) & ~t_vis).sum())
                else:
                    spill_px = 0
                c_now = layers.get(cover_name).alpha[y0:y1, x0:x1] >= 128
                c_s = source_layers.get(cover_name).alpha[y0:y1, x0:x1] >= 128
                spill_px += int((c_now & ~c_s & ~rest_solid).sum())
            else:
                ref = render_pose(source_layers, tree, vals, names={driver, parent_name}, box=roi)[..., 3] >= 128
                ref_closed = cv2.morphologyEx(ref.astype(np.uint8), cv2.MORPH_CLOSE, close_k) > 0
                allowed = ndimage.binary_fill_holes(ref_closed | ref | hinge_disk)
                spill_px = int(((pair[..., 3] >= 128) & ~allowed).sum())

        if gap_px > worst_gap:
            worst_gap = gap_px
            worst_angle = float(ang)
        worst_spill = max(worst_spill, spill_px)
        af = round(float(ang), 2)
        ok_here = (gap_px == 0 and spill_px == 0)
        pose_ok[af] = ok_here
        poses.append({"angle": af, "gap_px": gap_px, "spill_px": spill_px})

    safe_lo, safe_hi = 0.0, 0.0
    for af in sorted(a for a in pose_ok if a <= 0.0)[::-1]:
        if pose_ok[af]:
            safe_lo = af
        else:
            break
    for af in sorted(a for a in pose_ok if a >= 0.0):
        if pose_ok[af]:
            safe_hi = af
        else:
            break

    notes = []
    if rest_max > REST_MAX_DIFF:
        notes.append(f"rest diff {rest_max} > {REST_MAX_DIFF}")
    if not sc_driver["ok"]:
        notes.append(f"straight cut on {driver} ({sc_driver['count']} segment(s))")
    if not sc_parent["ok"]:
        notes.append(f"straight cut on {parent_name} ({sc_parent['count']} segment(s))")
    if worst_gap > 0:
        notes.append(f"{worst_gap} gap px observed at {worst_angle:+.1f} deg")
    if worst_spill > 0:
        notes.append(f"{worst_spill} spill px observed")

    return {
        "driver": driver,
        "parent": parent_name,
        "joint_kind": jk,
        "tested_poses": len(angles),
        "range": [lo, hi],
        "holds_range_note": [round(safe_lo, 1), round(safe_hi, 1)],
        "holds_text_note": _format_holds_text(safe_lo, safe_hi),
        "rest_max_diff": rest_max,
        "straight_cuts": {"driver": sc_driver, "parent": sc_parent},
        "worst_gap_px": worst_gap,
        "worst_angle": round(worst_angle, 2),
        "worst_spill_px": worst_spill,
        "poses": poses,
        "notes": notes,
        "findings": notes,  # informational alias; audit NEVER refuses
    }


check_joint = audit


# ---------------------------------------------------------------------------
# Subject-tree scoping & shared lift via `layer_steps._apply_lift_to_layerset`
# ---------------------------------------------------------------------------

def _subject_root(parts_map: dict[str, dict], name: str) -> str:
    """Walk `parent` links on the original tree (including virtual subject roots) to the top ancestor."""
    cur = name
    seen = set()
    while cur and cur not in seen:
        seen.add(cur)
        parent = (parts_map.get(cur) or {}).get("parent")
        if not parent:
            return cur
        cur = str(parent)
    return cur


def _is_scene_layer(la, parts_map: dict[str, dict]) -> bool:
    if la.role == "background":
        return True
    return (parts_map.get(la.name) or {}).get("role") == "scene"


def _subject_membership(orig_tree: dict | None, layers: layerset.LayerSet,
                        driver: str, parent_name: str | None,
                        *, caller_named=()) -> tuple[set[str], set[str], set[str]]:
    """Classify non-scene layers into `(same_subject, unknown_subject, other_subject)` from `orig_tree`.

    - `orig_tree` is read BEFORE dangling virtual-group parents are stripped, so two layers sharing a
      virtual subject parent (e.g. `ceramicist` -> `apron`, `body` -> `forearm`) are recognised as the
      same subject.
    - Layers explicitly named by the caller (`caller_named`) always belong to `same_subject`.
    - Layers belonging to a different tree branch/group are `other_subject` and are never touched.
    - Standalone layers (`parent=None` and no children in `orig_tree`) whose ownership the tree does not
      specify are `unknown_subject`: never touched automatically, reported to the caller as a question.
    """
    parts_map = {r["name"]: r for r in _tree_rows(orig_tree) if isinstance(r, dict) and r.get("name")}
    children_of: dict[str, set[str]] = {}
    for pname, prow in parts_map.items():
        par = prow.get("parent")
        if par:
            children_of.setdefault(str(par), set()).add(pname)

    called = {str(n) for n in (caller_named or ()) if n and str(n) != "*"}
    subject_root = _subject_root(parts_map, driver)

    same_subject: set[str] = {driver} | ({parent_name} if parent_name else set()) | called
    unknown_subject: set[str] = set()
    other_subject: set[str] = set()

    for la in layers.ordered():
        nm = la.name
        if nm in same_subject:
            continue
        prow = parts_map.get(nm) or {}
        if _is_scene_layer(la, parts_map) or la.role == "shadow" or prow.get("role") in ("shadow", "reflection"):
            continue
        root = _subject_root(parts_map, nm)
        if root == subject_root:
            same_subject.add(nm)
        elif prow.get("parent") or children_of.get(nm):
            other_subject.add(nm)
        else:
            unknown_subject.add(nm)
    return same_subject, unknown_subject, other_subject


def _classify_covered_layers(layers: layerset.LayerSet, tree: dict, driver: str,
                             *, parent_name: str | None = None,
                             orig_tree: dict | None = None,
                             caller_named=(),
                             step: float = 5.0) -> tuple[list[str], list[str], list[str]]:
    """Find non-scene layers strictly below `driver` overlapped at rest or in its sweep, split by subject tree."""
    ordered = layers.ordered()
    names = [la.name for la in ordered]
    if driver not in names:
        return [], [], []
    d_idx = names.index(driver)
    rows = {r["name"]: r for r in _tree_rows(tree)}
    orig_rows = {r["name"]: r for r in _tree_rows(orig_tree or tree)}
    d_mask = layers.get(driver).alpha >= 128
    d_area = int(d_mask.sum())
    if d_area == 0:
        return [], [], []

    row = rows.get(driver) or {}
    pin = row.get("joint") or {}
    ref_half = float(pin.get("half") or max(4.0, math.sqrt(d_area) * 0.25))
    dil_r = _part_px(0.18, ref_half, lo=1)
    min_overlap = max(4, int(round(0.002 * d_area)))

    d_zone = ndimage.binary_dilation(d_mask, iterations=dil_r)
    if pin and (row.get("motion") or {}).get("range"):
        lo, hi = map(float, row["motion"]["range"])
        h, w = layers.height, layers.width
        for ang in _motion_angles(lo, hi, step=max(step, 8.0)):
            if abs(ang) < 1e-6:
                continue
            M = layer_motion.matrix(tree, driver, {driver: float(ang)})
            d_rot = cv2.warpPerspective(d_mask.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST) > 0
            d_zone |= d_rot

    resolved_parent = parent_name or _seen_carrier(layers, rows, row) or row.get("parent")
    same_subj, unknown_subj, other_subj = _subject_membership(
        orig_tree or tree, layers, driver, resolved_parent, caller_named=caller_named
    )

    same_out, unknown_out, other_out = [], [], []
    pieces = layers.pieces()
    for la in ordered[:d_idx]:
        if not la.visible or la.blend != "normal" or la.role in ("background", "shadow"):
            continue
        prow = orig_rows.get(la.name) or rows.get(la.name) or {}
        if prow.get("role") in ("scene", "shadow", "reflection"):
            continue
        l_mask = la.alpha >= 128
        if not l_mask.any() or int((l_mask & d_zone).sum()) < min_overlap:
            continue
        if la.name in pieces:                   # paint of a layer that is listed itself
            continue
        if la.name in same_subj:
            same_out.append(la.name)
        elif la.name in other_subj:
            other_out.append(la.name)
        else:
            unknown_out.append(la.name)
    return same_out, unknown_out, other_out


def covered_subject_layers(layers: layerset.LayerSet, tree: dict, driver: str,
                           *, parent_name: str | None = None,
                           orig_tree: dict | None = None,
                           caller_named=(),
                           unknown_out: list[str] | None = None,
                           step: float = 5.0) -> list[str]:
    """Return same-subject or caller-named non-scene layers strictly below `driver` that `driver` overlaps.

    Unrelated layers (different tree branch) and standalone layers whose subject membership is not
    stated by `orig_tree` are never returned; standalone layers overlapping the sweep are appended to
    `unknown_out` (if provided) so the caller is asked with a note.
    """
    same_l, unknown_l, _ = _classify_covered_layers(
        layers, tree, driver, parent_name=parent_name, orig_tree=orig_tree,
        caller_named=caller_named, step=step,
    )
    if unknown_out is not None:
        unknown_out.extend(n for n in unknown_l if n not in unknown_out)
    return same_l


def _plate_rgb(plate, shape):
    rgb = np.ascontiguousarray(np.asarray(plate, dtype=np.uint8)[..., :3])
    if rgb.shape[:2] != shape:
        rgb = np.asarray(Image.fromarray(rgb).resize((shape[1], shape[0]), Image.Resampling.LANCZOS))
    return rgb


def _pick_direct_behind_layer(layers: layerset.LayerSet, orig_parts: dict[str, dict],
                              same_subject: set[str], driver: str, parent_name: str | None,
                              moving_mask: np.ndarray, ref_half: float):
    """Pick the figure's layer directly behind `driver` for unclaimed pixels inside the draft's figure outline.

    Never picks a scene/background/shadow layer or a layer outside `same_subject`. Prefers a touching
    same-subject `figure`/`character` layer (body/remainder), else the highest-z touching same-subject
    layer strictly below `driver`.
    """
    ordered = layers.ordered()
    names = [la.name for la in ordered]
    if driver not in names:
        return None
    d_idx = names.index(driver)
    zone = ndimage.binary_dilation(moving_mask, iterations=_part_px(0.18, ref_half, lo=2))
    cands = []
    for zi, la in enumerate(ordered[:d_idx]):
        if la.name == driver or la.name not in same_subject:
            continue
        if not la.visible or la.blend != "normal" or _is_scene_layer(la, orig_parts) or la.role == "shadow":
            continue
        prow = orig_parts.get(la.name) or {}
        if prow.get("role") in ("scene", "shadow", "reflection"):
            continue
        l_mask = la.alpha >= 128
        ov = int((l_mask & zone).sum())
        is_body = (la.role in ("figure", "character") or prow.get("role") in ("figure", "character"))
        not_parent = 1 if la.name != parent_name else 0
        cands.append((1 if is_body else 0, not_parent, 1 if ov > 0 else 0, ov, zi, la))
    if cands:
        # Prefer the figure's body/remainder layer, then a non-parent touching layer behind `driver`
        cands.sort(key=lambda t: (t[0], t[1], t[2], t[3], t[4]), reverse=True)
        return cands[0][5]
    if parent_name and parent_name in names and names.index(parent_name) < d_idx:
        pla = layers.get(parent_name)
        if not _is_scene_layer(pla, orig_parts):
            return pla
    return None


def _build_draft_subject_search(layers: layerset.LayerSet, orig_tree: dict | None,
                                same_subject: set[str], driver: str, parent_name: str | None,
                                *, base_search=None):
    """Build ONE-call search wrapper restricted to same-subject words + whole-subject root word.

    Returns `(search_fn, state)` where `state["finds"]` holds every mask returned on the draft
    and `state["words"]` holds the exact queried words.
    """
    orig_parts = {r["name"]: r for r in _tree_rows(orig_tree) if isinstance(r, dict) and r.get("name")}
    subj_words: list[str] = []
    root_words: list[str] = []

    def _add(w_list: list[str], raw: str):
        w = " ".join(str(raw or "").replace("_", " ").split()).strip()
        if w and w.casefold() not in {x.casefold() for x in w_list}:
            w_list.append(w)

    # Whole-subject root word(s) (e.g. virtual parent `woman`, `man`, `florist`, or character layer word)
    for seed_nm in (driver, parent_name):
        if not seed_nm:
            continue
        rt = _subject_root(orig_parts, seed_nm)
        if rt and rt != driver:
            _add(root_words, _word_for_layer(rt, orig_parts))
    # Same-subject non-scene layer words strictly below `driver` (plus `parent_name`)
    ordered = layers.ordered()
    names = [la.name for la in ordered]
    d_idx = names.index(driver) if driver in names else len(names)
    for la in ordered[:d_idx]:
        if la.name not in same_subject or la.name == driver:
            continue
        if not la.visible or la.blend != "normal" or _is_scene_layer(la, orig_parts) or la.role == "shadow":
            continue
        prow = orig_parts.get(la.name) or {}
        if prow.get("role") in ("scene", "shadow", "reflection"):
            continue
        w = _word_for_layer(la.name, orig_parts)
        _add(subj_words, w)
        if prow.get("role") in ("character", "figure"):
            _add(root_words, w)

    query_words = list(dict.fromkeys([*root_words, *subj_words]))
    state: dict = {"words": query_words, "root_words": root_words, "finds": [], "called": False}
    if base_search is None or not query_words:
        return None, state

    def _search_once(picture, _words):
        if not state["called"]:
            state["called"] = True
            state["finds"] = list(base_search(picture, query_words) or ())
        # Pass only part-level finds to `layer_rounds.lift` so the whole-subject root word does not
        # spawn a spurious new duplicate whole-figure layer; keep all finds in `state["finds"]`.
        part_set = {w.casefold() for w in subj_words}
        return [f for f in state["finds"] if str(f.get("word") or "").casefold() in part_set]

    return _search_once, state


def _figure_outline_in_draft(layers: layerset.LayerSet, orig_parts: dict[str, dict],
                             same_subject: set[str], driver: str, moving_mask: np.ndarray,
                             draft_finds: list[dict]) -> np.ndarray:
    """Build the subject/figure outline in the draft (non-moving same-subject layers + draft search finds)."""
    h, w = layers.height, layers.width
    known_subj = np.zeros((h, w), dtype=bool)
    unrelated_fg = np.zeros((h, w), dtype=bool)
    for la in layers.ordered():
        if la.name == driver or not la.visible or la.blend != "normal":
            continue
        if _is_scene_layer(la, orig_parts) or la.role == "shadow":
            continue
        prow = orig_parts.get(la.name) or {}
        if prow.get("role") in ("scene", "shadow", "reflection"):
            continue
        if la.name in same_subject:
            known_subj |= (la.alpha >= 128)
        else:
            unrelated_fg |= (la.alpha >= 128)

    fig = known_subj.copy()
    for f in (draft_finds or ()):
        fm = f.get("mask")
        if fm is None:
            continue
        m = np.asarray(fm, dtype=bool)
        if m.shape == (h, w) and m.any():
            # Keep only finds overlapping the known subject (never a second unrelated person in the scene)
            if not known_subj.any() or (m & known_subj).any():
                fig |= (m & ~unrelated_fg)

    if known_subj.any():
        # Any part of `moving_mask` flanked on opposite sides by the subject (or enclosed inside it)
        # lies inside the figure outline even when no search ran (CPU replay).
        fig |= (_behind(known_subj, moving_mask) & ~unrelated_fg)
        fig &= ~unrelated_fg
    return fig


def _ground_continuation(draft, moving, scene, subject, half):
    """Keep ground in a gap when its paint matches and joins the visible ground beside the subject."""
    from scipy.spatial import cKDTree
    import layer_own

    win = layer_own.window(moving, moving.shape, max(2, round(half)))
    touched, ground, body = moving[win], scene[win], subject[win]
    if not touched.any() or not ground.any() or not body.any():
        return np.zeros_like(moving)
    nearby = layer_own.grow(touched, max(2, round(half)))
    colours = layer_own.to_lab(draft[win])
    interior = ndimage.binary_erosion(body, iterations=2)
    samples = [colours[local & nearby & ~touched] for local in (ground, interior)]
    if min(map(len, samples)) < 3:
        return np.zeros_like(moving)
    query = colours[touched]
    g, b = (cKDTree(sample).query(query, k=3)[0][:, -1] for sample in samples)
    # Require a visibly better match to the ground than to the nearby body.
    likely = np.zeros_like(touched)
    likely[touched] = (g + 2 < b) & (g <= 2 * _measure_lab_noise(draft[win], ground & nearby, half) + 2)
    mask = np.zeros_like(moving)
    mask[win] = ndimage.binary_propagation(ground & nearby, mask=(ground | likely) & nearby, structure=np.ones((3, 3), bool)) & likely
    return mask


def _lift_limb_with_rounds(layers: layerset.LayerSet, work_tree: dict,
                           src_rgb: np.ndarray, emptied_rgb: np.ndarray,
                           driver: str, *, seed: int = 17,
                           chosen_id: str | None = None,
                           engine: str = "layer_fill_shared",
                           allowed_receivers: set[str] | None = None,
                           orig_tree: dict | None = None,
                           parent_name: str | None = None,
                           moving_mask: np.ndarray | None = None,
                           ref_half: float = 32.0,
                           search_fn=None, cut_with=None) -> tuple[layerset.LayerSet, np.ndarray, dict]:
    """Lift `driver` off the single draft via `layer_steps._apply_lift_to_layerset`.

    - Searches the same-subject words once on the draft (when `search_fn` is provided) so newly visible
      pixels go to the layer they belong to in the draft.
    - Inside the figure's outline in the draft (`draft_figure_mask`): ground (`scene`) is never taken;
      any unclaimed pixel goes to the figure's layer directly behind `driver`.
    - Outside `draft_figure_mask`: ground (`scene`) takes newly visible background pixels.
    - Unrelated layers outside `allowed_receivers` are never modified or reordered.
    """
    out = layers.copy()
    out.tree = copy.deepcopy(work_tree)
    orig_parts = {r["name"]: r for r in _tree_rows(orig_tree or work_tree) if isinstance(r, dict) and r.get("name")}
    same_subj = set(allowed_receivers) if allowed_receivers is not None else {
        la.name for la in layers.ordered() if not _is_scene_layer(la, orig_parts)
    }
    protected: dict[str, tuple[np.ndarray, np.ndarray | None, np.ndarray | None, list, float]] = {}
    if allowed_receivers is not None:
        for la in layers.ordered():
            if la.name in allowed_receivers or la.name == driver or _is_scene_layer(la, orig_parts):
                continue
            if la.role == "shadow" and (orig_parts.get(la.name) or {}).get("of") == driver:
                continue
            protected[la.name] = (
                la.rgba.copy(),
                la.made.copy() if la.made is not None else None,
                la.completed.copy() if la.completed is not None else None,
                copy.deepcopy(la.ways),
                float(la.z),
            )

    emp_u8 = _plate_rgb(emptied_rgb, (out.height, out.width))
    m_mask = moving_mask if moving_mask is not None else (layers.get(driver).alpha >= 128)
    # Strip stale pre-existing `made > 0` pixels (e.g. CPU `_tuck` continuation strips from `layerise`
    # rounds) strictly hidden inside `m_mask` on lower same-subject layers so `layer_rounds.lift`
    # replaces them cleanly with the new model-painted draft instead of keeping grainy tuck paint.
    d_idx_pre = next((i for i, la in enumerate(out.ordered()) if la.name == driver), len(out.ordered()))
    for la in out.ordered()[:d_idx_pre]:
        if la.name not in same_subj or _is_scene_layer(la, orig_parts) or la.role == "shadow":
            continue
        if la.made is not None:
            stale = m_mask & (la.made > 0)
            if stale.any():
                la.rgba[stale] = 0
                la.made[stale] = 0
                la.completed = la.made > 0
    wrapped_search, search_state = _build_draft_subject_search(
        layers, orig_tree or work_tree, same_subj, driver, parent_name, base_search=search_fn
    )
    depth_fn = (lambda _img, _d=out.depth_float(): _d) if out.depth is not None else None
    info = layer_steps._apply_lift_to_layerset(
        out, out.composite(), driver, emp_u8,
        candidate_id=str(chosen_id or ""), engine=str(engine), seed=int(seed),
        dest=None, search=wrapped_search, depth=depth_fn, look=False, cut_with=cut_with,
    )
    after = info.get("after") if info.get("after") is not None else emp_u8
    rest_updated = list(dict.fromkeys([*(info.get("updated_layers") or ()), *(info.get("added_layers") or ())]))

    # Protect unrelated non-scene layers byte-for-byte
    if protected:
        for pname, (orig_rgba, orig_made, orig_comp, orig_ways, _orig_z) in protected.items():
            if pname not in out.names():
                continue
            pla = out.get(pname)
            pla.rgba = orig_rgba
            pla.made = orig_made
            pla.completed = orig_comp
            pla.ways = orig_ways
            rest_updated = [n for n in rest_updated if n != pname]

    # Divide newly uncovered pixels strictly by the figure's outline in the draft:
    # - Inside `draft_figure_mask`: NEVER take scene/background; unclaimed pixels go to `direct_behind_layer`.
    # - Outside `draft_figure_mask`: ground (`scene`) fills any remaining hole.
    draft_fig = _figure_outline_in_draft(layers, orig_parts, same_subj, driver, m_mask, search_state["finds"])
    d_idx = next((i for i, la in enumerate(out.ordered()) if la.name == driver), len(out.ordered()))
    below_driver = out.ordered()[:d_idx]
    scene_layers_below = [la for la in below_driver if _is_scene_layer(la, orig_parts) and la.visible and la.blend == "normal"]
    subj_layers_below = [
        la for la in below_driver
        if la.name in same_subj and not _is_scene_layer(la, orig_parts)
        and la.visible and la.blend == "normal" and la.role != "shadow"
    ]

    # Use only the visible part of each surface as colour evidence.
    ground_seen = np.zeros_like(m_mask)
    body_seen = np.zeros_like(m_mask)
    for la in layers.ordered():
        if not la.visible or la.blend != "normal" or la.role == "shadow":
            continue
        visible = (la.alpha >= 128) & ~m_mask
        ground_seen[visible] = _is_scene_layer(la, orig_parts)
        body_seen[visible] = la.name in same_subj
    gap = _ground_continuation(after, m_mask & draft_fig, ground_seen, body_seen, ref_half)
    if gap.any() and scene_layers_below:
        ground = scene_layers_below[-1]
        for la in subj_layers_below:
            la.rgba[gap] = 0
            if la.made is not None:
                la.made[gap] = 0
                la.completed = la.made > 0
            if la.name not in rest_updated:
                rest_updated.append(la.name)
        ground.rgba[gap, :3] = after[gap]
        ground.rgba[gap, 3] = 255
        _record_made(ground, gap, {"way": "fill_behind", "for": driver, "engine": str(engine),
                                   "why": "ground continues between parts of the figure"})
        if ground.name not in rest_updated:
            rest_updated.append(ground.name)
        draft_fig &= ~gap
    else:
        gap[:] = False

    inside_fig = m_mask & draft_fig
    outside_fig = m_mask & ~draft_fig
    direct_behind = _pick_direct_behind_layer(out, orig_parts, same_subj, driver, parent_name, m_mask, ref_half)

    # 1. Strip any newly painted pixels on scene layers inside the figure's outline
    if inside_fig.any() and direct_behind is not None:
        for sla in scene_layers_below:
            orig_sla = layers.get(sla.name) if sla.name in layers.names() else None
            if sla.made is not None:
                bad_scene = inside_fig & (sla.made > 0)
                if bad_scene.any():
                    if orig_sla is not None:
                        sla.rgba[bad_scene] = orig_sla.rgba[bad_scene]
                        sla.made[bad_scene] = orig_sla.made[bad_scene] if orig_sla.made is not None else 0
                    else:
                        sla.rgba[bad_scene, 3] = 0
                        sla.made[bad_scene] = 0
                    sla.completed = sla.made > 0

        # 2. Any pixel inside `draft_figure_mask` not claimed by any same-subject layer below `driver`
        #    goes to `direct_behind` (body / remainder directly behind the arm), never to scene or empty.
        claimed_subj = np.zeros((out.height, out.width), dtype=bool)
        for la in subj_layers_below:
            claimed_subj |= (la.alpha >= 128)
        unclaimed = inside_fig & (~claimed_subj)
        if unclaimed.any():
            direct_behind.rgba[unclaimed, :3] = after[unclaimed]
            direct_behind.rgba[unclaimed, 3] = 255
            _record_made(direct_behind, unclaimed, {
                "way": "fill_behind", "for": driver, "engine": str(engine),
                "why": f"inside figure outline in draft behind {driver}",
            })
            if direct_behind.name not in rest_updated:
                rest_updated.append(direct_behind.name)

    # 3. Outside the figure's outline, ensure ground (`scene`) claims any hole left open
    if outside_fig.any() and scene_layers_below:
        claimed_any = np.zeros((out.height, out.width), dtype=bool)
        for la in below_driver:
            if la.visible and la.blend == "normal" and la.role != "shadow":
                claimed_any |= (la.alpha >= 128)
        open_ground = outside_fig & (~claimed_any)
        if open_ground.any():
            # Topmost scene layer below driver receives open ground pixels
            g_la = scene_layers_below[-1]
            g_la.rgba[open_ground, :3] = after[open_ground]
            g_la.rgba[open_ground, 3] = 255
            _record_made(g_la, open_ground, {
                "way": "fill_behind", "for": driver, "engine": str(engine),
                "why": f"ground outside figure outline behind {driver}",
            })
            if g_la.name not in rest_updated:
                rest_updated.append(g_la.name)

    # Record exactly how many newly painted pixels each receiver got
    painted_by_layer: dict[str, int] = {}
    for la in out.ordered():
        if la.name == driver or la.name not in layers.names():
            continue
        orig_la = layers.get(la.name)
        new_px = int((m_mask & (la.alpha >= 128) & np.any(la.rgba != orig_la.rgba, axis=2)).sum())
        if new_px > 0:
            painted_by_layer[la.name] = new_px

    return out, after, {
        "rest_updated": rest_updated,
        "painted_by_layer": painted_by_layer,
        "direct_behind_layer": direct_behind.name if direct_behind is not None else None,
        "draft_search_words": search_state["words"],
        "draft_search_hits": len(search_state["finds"]),
        "draft_figure_mask": draft_fig,
        "ground_in_gaps": int(gap.sum()),
        "shades": list(info.get("shades") or ()),
        "open": list(info.get("open") or ()),
        "rest_max_diff": int(layer_cleanup.rest_error(out, layers)["max"]),
    }


def _word_for_layer(name: str, parts_map: dict[str, dict]) -> str:
    row = parts_map.get(name) or {}
    w = str(row.get("word") or "").strip()
    if w:
        return w
    return name.replace("_", " ").strip()


def _moving_piece_inventory(layers: layerset.LayerSet, orig_tree: dict | None,
                            driver: str, along_names=(),
                            piece_masks: dict[str, np.ndarray] | None = None) -> tuple[str, np.ndarray, list[tuple[str, str, np.ndarray]]]:
    """Collect the whole moving piece (`driver` + `along` + owned non-character child layers in `orig_tree`).

    Preserves each piece's own mask when `piece_masks` is supplied (captured before `layer_work.join`
    merges `along` into `driver`) so removal is checked per piece rather than only over their sum.
    Never auto-attaches a separate `character`/`figure` child without explicit `along_names`.
    """
    parts_map = {r["name"]: r for r in _tree_rows(orig_tree) if isinstance(r, dict) and r.get("name")}
    layer_names = set(layers.names())
    pm_map = {str(k): np.asarray(v, dtype=bool) for k, v in (piece_masks or {}).items() if v is not None}

    picked: list[str] = [driver]
    merged_along_words: list[str] = []
    for nm in (along_names or ()):
        s = str(nm).strip()
        if not s or s == driver:
            continue
        if (s in layer_names or s in pm_map) and s not in picked:
            picked.append(s)
        elif s not in layer_names:
            w = _word_for_layer(s, parts_map)
            if w and w.casefold() not in {x.casefold() for x in merged_along_words}:
                merged_along_words.append(w)

    changed = True
    while changed:
        changed = False
        for pname, prow in parts_map.items():
            if pname in picked or pname not in layer_names:
                continue
            # Never sweep an independent character/figure into the moving piece unless explicitly named in `along`
            if prow.get("role") in ("scene", "shadow", "reflection", "character", "figure"):
                continue
            if prow.get("parent") in picked:
                la = layers.get(pname)
                if la.visible and la.blend == "normal" and la.role not in ("background", "shadow", "figure"):
                    picked.append(pname)
                    changed = True

    z_of = {la.name: la.z for la in layers.ordered()}
    # Put explicit `along`/held pieces first (front-to-back) so frontmost held items are repaired first
    picked_f2b = sorted(picked, key=lambda n: (0 if n != driver else 1, -z_of.get(n, 0.0)))
    items: list[tuple[str, str, np.ndarray]] = []
    combined_mask = np.zeros((layers.height, layers.width), dtype=bool)
    words: list[str] = []
    for nm in picked_f2b:
        if nm in pm_map and pm_map[nm].shape == (layers.height, layers.width):
            m = pm_map[nm]
        elif nm in layer_names:
            m = layers.get(nm).alpha >= 128
        else:
            continue
        if not m.any():
            continue
        w = _word_for_layer(nm, parts_map)
        items.append((nm, w, m))
        combined_mask |= m
        if w.casefold() not in {x.casefold() for x in words}:
            words.append(w)
    for mw in merged_along_words:
        if mw.casefold() not in {x.casefold() for x in words}:
            words.append(mw)

    if not words:
        combined_words = _word_for_layer(driver, parts_map)
    elif len(words) == 1:
        combined_words = words[0]
    elif len(words) == 2:
        combined_words = f"{words[0]} and {words[1]}"
    else:
        combined_words = ", ".join(words[:-1]) + f", and {words[-1]}"
    return combined_words, combined_mask, items


def _parse_say_spec(spec, default_thing: str, *, extra_belongs=()) -> dict | None:
    """Parse a caller's plain-words spec (`str` or `dict`) into `{thing, belongs, behind}`."""
    if spec is None:
        return None
    if isinstance(spec, dict):
        thing = str(spec.get("thing") or default_thing).strip()
        belongs = spec.get("belongs") or []
        if isinstance(belongs, str):
            belongs = [b.strip() for b in belongs.split(",") if b.strip()]
        else:
            belongs = list(belongs)
        behind = str(spec.get("behind") or spec.get("say") or "").strip() or None
    else:
        txt = str(spec).strip()
        if not txt:
            return None
        if "|" in txt:
            parts = [p.strip() for p in txt.split("|")]
            if len(parts) >= 3:
                belongs = [b.strip() for b in parts[1].split(",") if b.strip()]
                thing = parts[0] or default_thing
                behind = parts[2] or None
            else:
                thing = parts[0] or default_thing
                belongs = []
                behind = parts[1] or None
        else:
            thing = default_thing
            belongs = []
            behind = txt

    thing_cf = thing.casefold()
    bel_cf = " ".join(belongs).casefold()
    for eb in (extra_belongs or ()):
        ew = str(eb).strip()
        if ew and ew.casefold() not in thing_cf and ew.casefold() not in bel_cf:
            belongs.append(ew)
            bel_cf += " " + ew.casefold()
    return {"thing": thing, "belongs": belongs, "behind": behind}


def _cand_score_num(c: dict) -> float:
    s = c.get("score")
    if isinstance(s, (int, float)):
        return float(s)
    if isinstance(s, (tuple, list)) and s:
        last = s[-1]
        if isinstance(last, (int, float)):
            return float(last)
    return 999.0


def _check_pieces_gone(src_rgb: np.ndarray, cand_img: np.ndarray,
                       piece_items: list[tuple[str, str, np.ndarray]],
                       fallback_mask: np.ndarray, fallback_label: str,
                       *, ref_half: float = 32.0) -> dict:
    """Check EVERY moving piece individually against the original `src_rgb`, plus cumulative outside drift."""
    items = [(nm, pw, pm) for nm, pw, pm in (piece_items or ()) if pm.any()]
    if not items:
        items = [(fallback_label, fallback_label, fallback_mask)]

    per_piece: list[dict] = []
    stayed: list[dict] = []
    union_m = np.zeros(src_rgb.shape[:2], dtype=bool)
    for nm, pw, pm in items:
        union_m |= pm
        chk = layer_fill_shared.check_old_thing_gone(src_rgb, cand_img, pm, target_label=pw)
        row = {
            "name": nm,
            "label": pw,
            "checked": bool(chk.get("checked")),
            "gone": chk.get("gone"),
            "remaining_share": round(float(chk.get("remaining_share") or 0.0), 4),
            "largest_blob_share": round(float(chk.get("largest_blob_share") or 0.0), 4),
            **({"largest_blob_box": chk["largest_blob_box"]} if chk.get("largest_blob_box") is not None else {}),
            **({"warning": chk["warning"]} if chk.get("warning") else {}),
        }
        per_piece.append(row)
        if row["gone"] is False:
            stayed.append(row)

    # Measure cumulative drift strictly outside the moving piece + shadow margin against `src_rgb`
    shadow_r = _part_px(0.65, ref_half, lo=8)
    outside = ~ndimage.binary_dilation(union_m, iterations=shadow_r)
    outside_drift = 0.0
    if int(outside.sum()) >= 64:
        noise = _measure_paint_noise(src_rgb, outside, ref_half=ref_half)
        drift_lim = max(4.0 * noise, 12.0)
        diff_out = np.abs(cand_img[outside].astype(np.int16) - src_rgb[outside].astype(np.int16)).max(axis=1)
        outside_drift = round(float((diff_out > drift_lim).mean()), 4)

    all_gone = (len(stayed) == 0) if any(r["checked"] for r in per_piece) else None
    worst_rem = max((r["remaining_share"] for r in per_piece), default=0.0)
    worst_row = max(per_piece, key=lambda r: r["remaining_share"]) if per_piece else {}
    return {
        "checked": any(r["checked"] for r in per_piece),
        "gone": all_gone,
        "label": fallback_label,
        "remaining_share": round(float(worst_rem), 4),
        "largest_blob_share": float(worst_row.get("largest_blob_share") or 0.0),
        **({"largest_blob_box": worst_row["largest_blob_box"]} if worst_row.get("largest_blob_box") is not None else {}),
        "outside_drift_share": outside_drift,
        "stayed_pieces": [r["name"] for r in stayed],
        "per_piece": per_piece,
        **({"warning": "; ".join(f"{r['label']} stayed ({r['remaining_share']*100:.0f}%)" for r in stayed)} if stayed else {}),
    }


def _score_and_sort_removal_candidates(cands: list[dict], src_rgb: np.ndarray,
                                       target_mask: np.ndarray, target_label: str,
                                       *, piece_items: list[tuple[str, str, np.ndarray]] = (),
                                       ref_half: float = 32.0) -> list[dict]:
    """Score every candidate per moving piece + cumulative outside drift against `src_rgb`; kept drafts LAST."""
    for c in cands:
        img = _cand_full_image(c, src_rgb)
        if img is not None:
            chk = _check_pieces_gone(src_rgb, img, piece_items, target_mask, target_label, ref_half=ref_half)
        else:
            chk = {"checked": False, "gone": None, "remaining_share": 1.0, "outside_drift_share": 1.0, "stayed_pieces": [], "per_piece": []}
        c["removal_check"] = chk
        c["remaining_share"] = float(chk.get("remaining_share") or 0.0)
        per_p = chk.get("per_piece") or []
        c["mean_remaining_share"] = (
            float(sum(float(r.get("remaining_share") or 0.0) for r in per_p) / len(per_p))
            if per_p else float(c["remaining_share"])
        )
        c["stayed_count"] = len(chk.get("stayed_pieces") or ())
        c["outside_drift_share"] = float(chk.get("outside_drift_share") or 0.0)
        c["removal_gone"] = chk.get("gone")

    return sorted(cands, key=_removal_rank)


def _removal_rank(candidate: dict) -> tuple:
    gone = candidate.get("removal_gone")
    stayed_n = int(candidate.get("stayed_count") or 0)
    mean_rem = round(float(candidate.get("mean_remaining_share", candidate.get("remaining_share", 1.0))), 4)
    remaining = round(float(candidate.get("remaining_share", 1.0)), 4)
    drift = round(float(candidate.get("outside_drift_share", 0.0)), 4)
    if gone is True:
        return (0, not candidate.get("passed"), 0, mean_rem, remaining, drift, _cand_score_num(candidate))
    return (1 if gone is False else 2, False, stayed_n, mean_rem, remaining, drift, _cand_score_num(candidate))


def removal_names(cover_say=None, behind_say=None, behind_parts=None, opening_say=None):
    """The removals that one call of the joint draws, by the names that `pick` and the `for` of a draft use."""
    parts = list(behind_parts) if isinstance(behind_parts, dict) else []
    return [name for name, on in (("cover", cover_say), ("behind", behind_say), ("opening", opening_say)) if on] + parts


def _drafts(src, mask, spec, *, target_label, piece_items=(), neighbours=None, ref_half=32.0,
            seeds=(17, 18), runner=None, stage=None, priority=2, way="words", drafts=None):
    """One shared fill call. Keep every draft and its per-piece check for the caller. `drafts`: the asks for this removal."""
    goes = [{"name": word, "mask": m} for _, word, m in piece_items if m.any()] if len(piece_items) > 1 else []
    going = mask.copy()
    for item in goes:
        going |= item["mask"]
    staying = [{**item, "mask": item["mask"] & ~going} for item in (neighbours or ())]
    result = layer_fill_shared.fill_behind(
        src, mask, spec["thing"], belongs=spec.get("belongs"), behind=spec.get("behind"),
        neighbours=[item for item in staying if item["mask"].any()] or None, goes_too=goes or None,
        seeds=seeds, runner=runner, stage=stage, priority=priority, show_target=way,
        max_neighbour_retries=0, unattended=False, drafts=drafts,
    )
    return {**result, "candidates": _score_and_sort_removal_candidates(
        result.get("candidates") or [], src, mask, target_label, piece_items=piece_items, ref_half=ref_half)}


def _pick_fill_candidate(fill_res: dict, pick=None) -> tuple[dict | None, bool]:
    """Select a candidate from `layer_fill_shared.fill_behind` without discarding unpassed drafts.

    An explicit pick wins. Otherwise use the ranked removal checks where available.
    An unchecked or incomplete removal needs review. Other fills use their seam scores.
    """
    cands = list(fill_res.get("candidates") or ())
    if pick is not None:
        if isinstance(pick, int) and 1 <= pick <= len(cands):
            return cands[pick - 1], False
        pid = str(pick).strip()
        for c in cands:
            if c.get("id") == pid:
                return c, False
        choices = ", ".join(str(c["id"]) for c in cands) or "none"
        raise ValueError(f"Candidate {pick!r} is unavailable for this joint paint. Available candidates: {choices}"
                         + removal_drafts.not_drawn(pid, fill_res.get("failed_drafts")) + ".")
    if not cands:
        return None, False
    cands = removal_drafts.without_named_only(cands)
    checked = any("removal_gone" in c for c in cands)
    chosen = min(cands, key=lambda c: _draft_order(c, checked))
    return chosen, not (chosen.get("passed") and (not checked or chosen.get("removal_gone") is True))


def _draft_order(c, checked):
    """What a choice without an eye goes by, the first thing first. `taken_because` names the one that decided."""
    if checked:         # as the shared choice: what still stands comes after what is gone, and a moved staying thing after both of one kind
        gone, *rest = _removal_rank(c)
        return (gone, bool(c.get("moved_stays")), *rest)
    left = float(c.get("remaining_share") or 0.0)
    return (0, bool(c.get("moved_stays")), not c.get("passed"), 0, left, left, float(c.get("outside_drift_share") or 0.0), _cand_score_num(c))


def taken_because(cands, chosen):
    """Why `_pick_fill_candidate` took this draft without an eye on it, in words: where it is first ahead of the next best one."""
    drawn = list(cands)
    cands = removal_drafts.without_named_only(drawn)
    if len(cands) < 2:
        return "the others were drawn by a model that is only taken by name" if len(drawn) > 1 else "it is the only one to choose from"
    checked = any("removal_gone" in c for c in cands)
    mine = _draft_order(chosen, checked)
    after = min(_draft_order(c, checked) for c in cands if c is not chosen)
    left = "least of the removed thing is left in it"
    says = ("the removed thing is gone in it, and not in the others" if mine[0] == 0 else
            "the others could not be checked for the removed thing, though it still stands in part in this one",
            "what should stay is in its place", "it passed the checks of the join", "fewest pieces of the removed thing are left in it",
            f"{left} ({mine[4]:.1%} on average)", f"{left} ({mine[5]:.1%})",
            f"it changes least beside the removed place ({float(chosen.get('outside_drift_share') or 0):.1%})", "its join is the closest")
    return next((say for say, a, b in zip(says, mine, after) if a != b), "it is the first of drafts that measure the same")


def _cand_full_image(cand: dict | None, source_rgb: np.ndarray) -> np.ndarray | None:
    """Reconstruct a full-canvas RGB candidate from either `image` or `patch`+`patch_box` (`layer_fill_shared`)."""
    if cand is None:
        return None
    if cand.get("image") is not None:
        return np.asarray(cand["image"], dtype=np.uint8)[..., :3]
    if cand.get("patch") is not None and cand.get("patch_box") is not None:
        out = np.asarray(source_rgb, dtype=np.uint8)[..., :3].copy()
        px0, py0, px1, py1 = (int(v) for v in cand["patch_box"])
        out[py0:py1, px0:px1] = np.asarray(cand["patch"], dtype=np.uint8)[..., :3]
        return out
    rp = cand.get("raw_path")
    if rp and Path(rp).is_file():
        return np.asarray(Image.open(rp).convert("RGB"), dtype=np.uint8)
    return None


def _save_fill_candidates(cands: list[dict], cand_dir: Path, prefix: str, source_rgb: np.ndarray) -> list[dict]:
    """Save every 1:1 candidate image to `cand_dir` plus `<prefix>_sheet.png` with per-piece kept shares."""
    from PIL import ImageDraw

    cand_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    thumbs = []
    for idx, c in enumerate(cands, 1):
        fname = f"{prefix}_{idx:02d}_{c.get('id', idx)}.png"
        img = _cand_full_image(c, source_rgb)
        if img is not None:
            Image.fromarray(img).save(cand_dir / fname)
            thumbs.append((c, img))
        rem = c.get("remaining_share")
        chk = c.get("removal_check") or {}
        rows.append({
            "index": idx,
            "id": c.get("id"),
            "mode": c.get("mode"),
            "way": c.get("way"),
            "seed": c.get("seed"),
            "engine": c.get("engine"),
            **{k: c[k] for k in ("prompt", "own_words", "drawn_at") if c.get(k)},
            "file": fname,
            "passed": bool(c.get("passed")),
            "removal_gone": c.get("removal_gone"),
            "remaining_share": round(float(rem), 4) if rem is not None else None,
            "outside_drift_share": round(float(c.get("outside_drift_share") or 0.0), 4),
            **({"per_piece": chk["per_piece"]} if chk.get("per_piece") else {}),
            **({"base_draft": c["base_draft"], "remaining_piece": c.get("remaining_piece")} if c.get("base_draft") else {}),
            "issues": list(c.get("issues") or c.get("notes") or ()),
        })

    if thumbs:
        th_max = 320
        ih, iw = thumbs[0][1].shape[:2]
        scale = min(1.0, float(th_max) / float(max(iw, ih)))
        tw, th = max(64, int(round(iw * scale))), max(64, int(round(ih * scale)))
        lbl_w, gap, hdr = 260, 8, 28
        sheet = Image.new("RGB", (tw + lbl_w + gap * 3, len(thumbs) * (th + gap) + hdr + gap), (26, 26, 30))
        dr = ImageDraw.Draw(sheet)
        f = _ui_font(14)
        dr.text((gap, 6), f"{prefix} candidates (cleanest first; kept-piece drafts last)", fill=(240, 240, 240), font=f)
        for ri, (c, img) in enumerate(thumbs):
            oy = hdr + ri * (th + gap)
            tile = Image.fromarray(img).resize((tw, th), Image.Resampling.LANCZOS)
            sheet.paste(tile, (gap, oy))
            rem = float(c.get("remaining_share") or 0.0)
            drift = float(c.get("outside_drift_share") or 0.0)
            gone = c.get("removal_gone")
            status_tag = "KEPT" if gone is False else ("gone" if gone is True else "unchecked")
            col = (255, 130, 120) if gone is False else (140, 240, 160)
            tx = tw + gap * 2
            dr.text((tx, oy + 6), f"{ri + 1}. {c.get('id', ri + 1)} | {c.get('way') or c.get('mode', 'draft')}"
                    + (f" | {c['engine']}" if removal_drafts.told(cands) else ""), fill=(245, 245, 245), font=f)
            dr.text((tx, oy + 26), f"kept: {rem * 100.0:.1f}% ({status_tag})", fill=col, font=f)
            dr.text((tx, oy + 46), f"out drift: {drift * 100.0:.1f}%", fill=(200, 200, 205), font=f)
            y_cur = oy + 66
            for pp in ((c.get("removal_check") or {}).get("per_piece") or ())[:3]:
                pcol = (255, 145, 135) if pp.get("gone") is False else (165, 225, 180)
                dr.text((tx, y_cur), f"  {str(pp.get('label', ''))[:16]}: {pp.get('remaining_share', 0)*100:.0f}%", fill=pcol, font=f)
                y_cur += 18
            if c.get("base_draft"):
                dr.text((tx, y_cur), f"from: {c['base_draft']} ({c.get('remaining_piece', '')})", fill=(180, 210, 250), font=f)
        removal_drafts.with_legend(sheet, cands).save(cand_dir / f"{prefix}_sheet.png")
    return rows


def build_opening_from_draft(source_layers: layerset.LayerSet, tree: dict, driver: str,
                             draft_rgb: np.ndarray, *, parent_name: str | None = None) -> np.ndarray:
    """Build a purely geometric opening interior RGBA behind both parts from a `draft_join`-aligned draft.

    No per-part colour thresholds or hardcoded coordinates: determines the open vs closed end of the
    joint's range from centroid separation, keeps the opening cavity inside the closed extreme's filled
    hull near the pivot so nothing pokes outside when closed, and softly feathers the open rim.
    """
    rows = _tree_rows(tree)
    parts = {r["name"]: r for r in rows}
    row = parts[driver]
    parent_name = parent_name or _seen_carrier(source_layers, parts, row) or row["parent"]

    h, w = source_layers.height, source_layers.width
    p_own = source_layers.get(parent_name).alpha >= 128
    d_own = source_layers.get(driver).alpha >= 128
    pin = row["joint"]
    px, py = float(pin["x"]), float(pin["y"])
    half = max(2.0, float(pin.get("half") or 32.0))
    lo, hi = map(float, row["motion"]["range"])

    drgb = np.asarray(draft_rgb, dtype=np.uint8)
    if drgb.ndim == 3 and drgb.shape[2] == 4:
        drgb = drgb[..., :3]
    if drgb.shape[:2] != (h, w):
        drgb = np.asarray(Image.fromarray(drgb).resize((w, h), Image.Resampling.LANCZOS))

    def _centroid(m: np.ndarray) -> np.ndarray:
        ys, xs = np.nonzero(m)
        if not len(xs):
            return np.array([px, py], dtype=np.float64)
        return np.array([float(xs.mean()), float(ys.mean())], dtype=np.float64)

    p_c = _centroid(p_own)
    M_lo = layer_motion.matrix(tree, driver, {driver: lo})
    M_hi = layer_motion.matrix(tree, driver, {driver: hi})
    d_lo = cv2.warpPerspective(d_own.astype(np.uint8), M_lo, (w, h), flags=cv2.INTER_NEAREST) > 0
    d_hi = cv2.warpPerspective(d_own.astype(np.uint8), M_hi, (w, h), flags=cv2.INTER_NEAREST) > 0
    # The closed extreme brings driver closer to parent (smaller centroid distance)
    d_closed = d_lo if np.linalg.norm(_centroid(d_lo) - p_c) <= np.linalg.norm(_centroid(d_hi) - p_c) else d_hi

    yy, xx = np.mgrid[:h, :w]
    dist = np.hypot(xx - px, yy - py)
    # Reach covers the joint opening cavity (~3.2 * half for beaks/jaws, or full driver footprint for lids)
    order_names = [la.name for la in source_layers.ordered()]
    front_moves = order_names.index(driver) > order_names.index(parent_name)
    if front_moves:
        # Lid/door over box/chest: opening sits behind the moving lid at rest (clipped by hide() at rest)
        op_mask = d_own & ~p_own
        alpha_u8 = (op_mask.astype(np.uint8) * 255)
    else:
        # Jaw/beak moving below carrier: strictly inside the closed union & within 3.2*half of hinge
        closed_hull = ndimage.binary_fill_holes(p_own | d_closed)
        max_r = max(4.0, 3.2 * half)
        op_mask = (p_own | d_own) & closed_hull & (dist <= max_r)
        fade = np.clip((max_r - dist) / max(1.0, 0.45 * half), 0.0, 1.0)
        alpha_u8 = np.where(op_mask, np.clip(np.rint(fade * 255.0), 0, 255), 0).astype(np.uint8)

    op_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    m = alpha_u8 > 0
    op_rgba[m, :3] = drgb[m]
    op_rgba[m, 3] = alpha_u8[m]
    return layerset.bleed_colour(op_rgba, radius=_part_px(0.09, half, lo=1))


def _ui_font(size: int = 15):
    from PIL import ImageFont
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                pass
    return ImageFont.load_default()


def render_alone_sheet(layers: layerset.LayerSet, driver: str, parent_name: str,
                       *, ground: tuple[int, int, int] = (128, 128, 128),
                       max_tile: int = 1400,
                       box: tuple[int, int, int, int] | None = None,
                       zoom: int = 1) -> Image.Image:
    """Render BOTH layers (`driver` and `parent_name`) ALONE on `ground` side by side."""
    from PIL import ImageDraw

    d_la = layers.get(driver)
    p_la = layers.get(parent_name)
    h, w = layers.height, layers.width
    if box is not None:
        x0, y0, x1, y1 = box
    else:
        boxes = [b for b in (d_la.bbox(), p_la.bbox()) if b is not None]
        if boxes:
            x0 = min(b[0] for b in boxes)
            y0 = min(b[1] for b in boxes)
            x1 = max(b[2] for b in boxes)
            y1 = max(b[3] for b in boxes)
            pad = max(16, int(round(0.06 * max(x1 - x0, y1 - y0))))
            x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
            x1, y1 = min(w, x1 + pad), min(h, y1 + pad)
        else:
            x0, y0, x1, y1 = 0, 0, w, h

    cw, ch = max(1, x1 - x0), max(1, y1 - y0)
    z = max(1, int(zoom))
    if z > 1:
        tw, th = cw * z, ch * z
        resamp = Image.Resampling.NEAREST
    else:
        scale = min(1.0, float(max_tile) / float(max(cw, ch)))
        tw, th = max(64, int(round(cw * scale))), max(64, int(round(ch * scale)))
        resamp = Image.Resampling.LANCZOS

    d_img = Image.fromarray(composite_on_ground(d_la.rgba[y0:y1, x0:x1], ground))
    p_img = Image.fromarray(composite_on_ground(p_la.rgba[y0:y1, x0:x1], ground))
    if (tw, th) != (cw, ch):
        d_img = d_img.resize((tw, th), resamp)
        p_img = p_img.resize((tw, th), resamp)

    hdr = 30
    gap = 8
    sheet = Image.new("RGB", (tw * 2 + gap * 3, th + hdr + gap), (26, 26, 30))
    dr = ImageDraw.Draw(sheet)
    f = _ui_font(15)
    dr.text((gap + 4, 6), f"moving part alone ({driver})", fill=(240, 240, 240), font=f)
    dr.text((tw + gap * 2 + 4, 6), f"neighbour / carrier alone ({parent_name})", fill=(240, 240, 240), font=f)
    sheet.paste(d_img, (gap, hdr))
    sheet.paste(p_img, (tw + gap * 2, hdr))
    return sheet


def _joint_crop_box(layers: layerset.LayerSet, tree: dict, driver: str, *, carried=()) -> tuple[int, int, int, int]:
    """Tight crop box `(x0, y0, x1, y1)` enclosing the swept moving part and joint neighbourhood."""
    rows = _tree_rows(tree)
    row = next(r for r in rows if r["name"] == driver)
    pin = row["joint"]
    px, py = float(pin["x"]), float(pin["y"])
    half = float(pin.get("half") or 36.0)
    lo, hi = map(float, row["motion"]["range"])
    h, w = layers.height, layers.width

    boxes = [box for name in (driver, *carried) if (box := layers.get(name).bbox())]
    if not boxes:
        return (0, 0, w, h)
    xs, ys, rights, bottoms = zip(*boxes)
    cx0, cy0, cx1, cy1 = min(xs), min(ys), max(rights), max(bottoms)
    corners = np.array([[cx0, cy0], [cx1, cy0], [cx1, cy1], [cx0, cy1]], dtype=np.float64)
    pts = [corners, np.array([[px - 2.6 * half, py - 2.6 * half], [px + 2.6 * half, py + 2.6 * half]])]
    for a in (lo, hi):
        pts.append(layer_motion.points(tree, driver, {driver: a}, corners))
    all_p = np.vstack(pts)
    span = max(float(all_p[:, 0].max() - all_p[:, 0].min()), float(all_p[:, 1].max() - all_p[:, 1].min()))
    pad = max(4, int(round(0.18 * span)))
    return (
        max(0, int(math.floor(float(all_p[:, 0].min()) - pad))),
        max(0, int(math.floor(float(all_p[:, 1].min()) - pad))),
        min(w, int(math.ceil(float(all_p[:, 0].max()) + pad))),
        min(h, int(math.ceil(float(all_p[:, 1].max()) + pad))),
    )


def _fg_layer_names(layers: layerset.LayerSet, rows: list[dict], driver: str, parent_name: str) -> set[str]:
    parts_by_name = {r["name"]: r for r in rows}
    fg_names = {driver, parent_name}
    for la in layers.ordered():
        if any(way.get("from") == f"opening:{driver}" for way in la.ways):
            fg_names.add(la.name)
        prow = parts_by_name.get(la.name) or {}
        if la.role == "shadow" and prow.get("of") == driver:
            fg_names.add(la.name)
    return fg_names


def _preview_pair(stack, driver, foreground, box, angle):
    pose = {driver: angle}
    isolated = _render_pose(stack, pose, names=foreground, box=box)
    picture = _render_pose(stack, pose, box=box)
    return tuple(composite_on_ground(image, (128, 128, 128)) for image in (isolated, picture))


def check_figure_interior_at_ends(layers: layerset.LayerSet, tree: dict, driver: str,
                                  figure_mask: np.ndarray | None,
                                  *, orig_tree: dict | None = None) -> dict:
    """No-eye check at both ends of `[lo, hi]`: inside `figure_mask` (figure in the draft),
    no pixel may show `scene` or nothing (transparent hole). Returns factual notes only (never refuses).
    """
    if figure_mask is None or not np.asarray(figure_mask, dtype=bool).any():
        return {"checked": False, "ok": True, "worst_scene_px": 0, "worst_hole_px": 0, "ends": [], "notes": []}
    fig = np.asarray(figure_mask, dtype=bool)
    work_tree = copy.deepcopy(tree)
    known = set(layers.names())
    for p in _tree_rows(work_tree):
        if p.get("parent") and p["parent"] not in known:
            p.pop("parent", None)
    rows = _tree_rows(work_tree)
    row = next((r for r in rows if r["name"] == driver), None)
    if not row or not (row.get("motion") or {}).get("range"):
        return {"checked": False, "ok": True, "worst_scene_px": 0, "worst_hole_px": 0, "ends": [], "notes": []}
    lo, hi = map(float, row["motion"]["range"])
    end_angles = [lo, hi] if abs(hi - lo) > 1e-6 else [lo]
    orig_parts = {r["name"]: r for r in _tree_rows(orig_tree or tree) if isinstance(r, dict) and r.get("name")}
    non_scene = {
        la.name for la in layers.ordered()
        if la.visible and la.blend == "normal" and not _is_scene_layer(la, orig_parts)
    }

    def _box_of(m: np.ndarray):
        ys, xs = np.nonzero(m)
        if not len(xs):
            return None
        return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]

    stack = layer_move.Stack(layers, tree=work_tree)
    # Exclude pixels that already showed scene or were transparent at rest (e.g. open grass gaps
    # enclosed between crouching limbs) so only newly exposed interior defects are reported.
    ns_rest = _render_pose(stack, {}, names=non_scene)
    full_rest = _render_pose(stack, {})
    rest_hole = fig & (full_rest[..., 3] < 200)
    rest_scene = fig & (ns_rest[..., 3] < 200) & (full_rest[..., 3] >= 200)
    ends = []
    notes = []
    worst_scene = 0
    worst_hole = 0
    for ang in end_angles:
        pose = {driver: float(ang)}
        ns_rgba = _render_pose(stack, pose, names=non_scene)
        full_rgba = _render_pose(stack, pose)
        hole_m = fig & (~rest_hole) & (full_rgba[..., 3] < 200)
        scene_m = fig & (~rest_scene) & (ns_rgba[..., 3] < 200) & (full_rgba[..., 3] >= 200)
        h_px, s_px = int(hole_m.sum()), int(scene_m.sum())
        h_box, s_box = _box_of(hole_m), _box_of(scene_m)
        worst_scene = max(worst_scene, s_px)
        worst_hole = max(worst_hole, h_px)
        ends.append({
            "angle": round(float(ang), 1),
            "hole_px": h_px,
            "hole_box": h_box,
            "scene_px": s_px,
            "scene_box": s_box,
            "ok": (h_px == 0 and s_px == 0),
        })
        if s_px > 0:
            notes.append(f"at {ang:+.0f} deg scene shows inside figure ({s_px} px at {s_box})")
        if h_px > 0:
            notes.append(f"at {ang:+.0f} deg empty hole inside figure ({h_px} px at {h_box})")
    return {
        "checked": True,
        "ok": len(notes) == 0,
        "worst_scene_px": worst_scene,
        "worst_hole_px": worst_hole,
        "ends": ends,
        "notes": notes,
    }


def render_ends_1to1(layers: layerset.LayerSet, tree: dict, driver: str,
                     parent_name: str, behind_rgb: np.ndarray,
                     out_png: Path, *, box: tuple[int, int, int, int] | None = None,
                     figure_interior: dict | None = None) -> dict:
    """Render both ends of the turn (`lo`, `hi`) at exact 1:1 native pixels of the picture
    (no downscaling): top row on mid-grey, bottom row in the picture, with figure-interior callouts."""
    from PIL import ImageDraw

    work_tree = copy.deepcopy(tree)
    known = set(layers.names())
    for p in _tree_rows(work_tree):
        if p.get("parent") and p["parent"] not in known:
            p.pop("parent", None)
    rows = _tree_rows(work_tree)
    row = next(r for r in rows if r["name"] == driver)
    lo, hi = map(float, row["motion"]["range"])
    crop_box = box if box is not None else _joint_crop_box(layers, work_tree, driver)
    x0, y0, x1, y1 = crop_box
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)

    fg_names = _fg_layer_names(layers, rows, driver, parent_name)
    stack = layer_move.Stack(layers, tree=work_tree)
    f_sub = _ui_font(15)
    hdr_h, lbl_w, gap = 34, 96, 8
    sheet = Image.new("RGB", (lbl_w + 2 * bw + 3 * gap, hdr_h + 2 * bh + 3 * gap), (26, 26, 30))
    dr = ImageDraw.Draw(sheet)
    dr.text((10, hdr_h + bh // 2 - 8), "on grey", fill=(225, 225, 225), font=f_sub)
    dr.text((10, hdr_h + bh + gap + bh // 2 - 8), "in picture", fill=(225, 225, 225), font=f_sub)
    end_by_ang = {round(float(e["angle"]), 1): e for e in ((figure_interior or {}).get("ends") or ())}
    for ci, ang in enumerate((lo, hi)):
        ox = lbl_w + gap + ci * (bw + gap)
        end_rec = end_by_ang.get(round(float(ang), 1)) or {}
        bad_txt = ""
        if end_rec.get("scene_px") or end_rec.get("hole_px"):
            bad_txt = f" [fig: scene={end_rec.get('scene_px', 0)} hole={end_rec.get('hole_px', 0)}]"
        dr.text((ox + 8, 8), f"{ang:+.0f} deg (1:1){bad_txt}", fill=(255, 160, 140) if bad_txt else (245, 245, 245), font=f_sub)
        grey, pic = _preview_pair(stack, driver, fg_names, crop_box, ang)
        sheet.paste(Image.fromarray(grey), (ox, hdr_h))
        sheet.paste(Image.fromarray(pic), (ox, hdr_h + bh + gap))
        # Mark the exact place on the bottom (in-picture) tile when scene or nothing shows inside figure
        for bkey, bcol in (("scene_box", (255, 220, 60)), ("hole_box", (255, 80, 80))):
            b = end_rec.get(bkey)
            if b is not None:
                rx0, ry0 = max(0, b[0] - x0), max(0, b[1] - y0)
                rx1, ry1 = min(bw - 1, b[2] - x0), min(bh - 1, b[3] - y0)
                if rx1 > rx0 and ry1 > ry0:
                    dr.rectangle([ox + rx0, hdr_h + bh + gap + ry0, ox + rx1, hdr_h + bh + gap + ry1], outline=bcol, width=2)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    out_meta = {"box": [int(x0), int(y0), int(x1), int(y1)], "tile_size": [int(bw), int(bh)], "scale": 1.0}
    if figure_interior is not None:
        out_meta["figure_interior"] = figure_interior
    return out_meta


def render_turning_sheet_and_webp(layers: layerset.LayerSet, tree: dict, driver: str,
                                  parent_name: str, behind_rgb: np.ndarray,
                                  out_png: Path, out_webp: Path | None = None,
                                  *, tile_max: int = 340) -> None:
    """Render 7-pose turning sheet (3 positions each side of rest on grey & in picture) + looping WebP."""
    from PIL import ImageDraw

    rows = _tree_rows(tree)
    row = next(r for r in rows if r["name"] == driver)
    lo, hi = map(float, row["motion"]["range"])
    box = _joint_crop_box(layers, tree, driver)

    x0, y0, x1, y1 = box
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    tw = min(tile_max, bw)
    th = max(120, int(round(tw * bh / bw)))
    if th > int(tile_max * 1.25):
        th = int(tile_max * 1.25)
        tw = max(120, int(round(th * bw / bh)))

    fg_names = _fg_layer_names(layers, rows, driver, parent_name)
    stack = layer_move.Stack(layers, tree=tree)

    angles_7 = [lo, lo * 2 / 3, lo / 3, 0.0, hi / 3, hi * 2 / 3, hi]
    f_sub = _ui_font(14)
    hdr_h, lbl_w, gap = 32, 92, 6
    sheet = Image.new("RGB", (lbl_w + len(angles_7) * (tw + gap) + gap, hdr_h + 2 * (th + gap) + gap), (26, 26, 30))
    dr = ImageDraw.Draw(sheet)
    dr.text((10, hdr_h + th // 2 - 8), "on grey", fill=(225, 225, 225), font=f_sub)
    dr.text((10, hdr_h + th + gap + th // 2 - 8), "in picture", fill=(225, 225, 225), font=f_sub)
    for ci, ang in enumerate(angles_7):
        ox = lbl_w + gap + ci * (tw + gap)
        lbl = "rest" if abs(ang) < 1e-6 else f"{ang:+.0f} deg"
        dr.text((ox + 8, 7), lbl, fill=(150, 235, 255) if abs(ang) < 1e-6 else (245, 245, 245), font=f_sub)
        grey, pic = _preview_pair(stack, driver, fg_names, box, ang)
        sheet.paste(Image.fromarray(grey).resize((tw, th), Image.Resampling.LANCZOS), (ox, hdr_h))
        sheet.paste(Image.fromarray(pic).resize((tw, th), Image.Resampling.LANCZOS), (ox, hdr_h + th + gap))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)

    if out_webp is not None:
        wt = min(420, bw)
        wh = max(160, int(round(wt * bh / bw)))
        if wh > 480:
            wh = 480
            wt = max(160, int(round(wh * bw / bh)))
        seq = [0.0, hi * 0.33, hi * 0.67, hi, hi, hi * 0.67, hi * 0.33,
               0.0, lo * 0.33, lo * 0.67, lo, lo, lo * 0.67, lo * 0.33]
        frames = []
        for ang in seq:
            grey, pic = _preview_pair(stack, driver, fg_names, box, ang)
            fr = Image.new("RGB", (wt * 2 + 12, wh + 30), (24, 24, 28))
            fdr = ImageDraw.Draw(fr)
            albl = "rest" if abs(ang) < 1e-6 else f"{ang:+.0f} deg"
            fdr.text((8, 6), f"on grey ({albl})", fill=(235, 235, 235), font=f_sub)
            fdr.text((wt + 16, 6), f"in picture ({albl})", fill=(235, 235, 235), font=f_sub)
            fr.paste(Image.fromarray(grey).resize((wt, wh), Image.Resampling.LANCZOS), (4, 28))
            fr.paste(Image.fromarray(pic).resize((wt, wh), Image.Resampling.LANCZOS), (wt + 8, 28))
            frames.append(fr)
        frames[0].save(out_webp, save_all=True, append_images=frames[1:], duration=130, loop=0, quality=88, method=4)


# ---------------------------------------------------------------------------
# Entry point for `layer_work.py` (`do="under"`) and assembly export
# ---------------------------------------------------------------------------

def run_joint(layers: layerset.LayerSet, tree: dict, driver: str,
              *, source_rgb: np.ndarray | None = None,
              parent_name: str | None = None,
              cover_name: str | None = None,
              along_names=(),
              piece_masks: dict[str, np.ndarray] | None = None,
              about=None,
              range_deg=None,
              draft_rgb: np.ndarray | None = None,
              cutout_alpha: np.ndarray | None = None,
              behind_rgb: np.ndarray | None = None,
              seam="auto",
              behind_part_rgbs: dict[str, np.ndarray] | None = None,
              opening_rgba: np.ndarray | None = None,
              joint_kind: str | None = None,
              cover_say=None,
              behind_say=None,
              behind_parts=None,
              opening_say=None,
              shadow: str | None = None,
              pick=None,
              cutout_second_look: bool = True,
              seed: int = 17, prompt: str | None = None,
              runner=None, search_fn=None, dest: str | Path | None = None,
              step: float = 5.0, drafts=None, emptied=None, stop_at=None, redraw=None) -> tuple[layerset.LayerSet, dict]:
    """One-call joint builder for `layer_work.py` (`do='under'`).

    - Applies caller `parent_name`, `about` (`[x,y]` or `[x,y,half]`), `range_deg`, and `shadow` fields.
    - Scopes under-painting strictly to layers of the same subject (from `tree`) or layers explicitly
      named by the caller (`behind_parts` / `behind_part_rgbs`), leaving unrelated layers untouched and
      noting any standalone layers of unknown ownership in `part_behind["questions"]`.
    - Lifts `driver` off what lies behind it via `layer_rounds.lift` (when `behind_say` + `runner` or
      `behind_rgb` is given): presents labelled words and hole drafts for the caller to choose, and writes `alone.png` and `behind.png`.
    - Type A (`cover`): drafts cover removal via `layer_fill_shared.fill_behind` + `draft_join.join`,
      saves all 1:1 candidates, outlines via `cutout.dual_matte`, applies rounded stump (`apply_cover_candidate`).
    - Type B (`divided`): applies rig-artist round source cap (`apply_divided_surface`).
    - Opening (`opening_say` / `opening_rgba`): drafts via `layer_fill_shared.fill_behind`, places behind both parts.
    - Saves `alone.png`, `ends.png` (1:1 native pixels), `behind.png`, `turn.png`, `turn.webp`, and `candidates/`.
    - `drafts`: what the caller asks of the drafts (`removal_drafts.asks`). `for` names cover, behind, opening or a layer of
      `behind_parts` where one call has several removals.
    - `check_straight_cuts` and `audit` strictly write notes and refuse nothing.
    """
    orig_tree = tree or {"schema": "artpipe.parttree/1", "width": layers.width, "height": layers.height, "parts": []}
    work_tree = copy.deepcopy(orig_tree)
    parts_list = work_tree.setdefault("parts", [])
    parts_map = {r["name"]: r for r in parts_list}
    if driver not in parts_map:
        row = {"name": driver, "role": "object"}
        parts_list.append(row)
        parts_map[driver] = row
    else:
        row = parts_map[driver]

    if parent_name:
        row["parent"] = parent_name
        if parent_name not in parts_map:
            prow = {"name": parent_name, "role": "object"}
            parts_list.append(prow)
            parts_map[parent_name] = prow
    if about is not None:
        if isinstance(about, dict):
            row["joint"] = {"x": float(about["x"]), "y": float(about["y"]),
                            "half": float(about.get("half") or 32.0), "by": "caller"}
        else:
            vals = list(about)
            row["joint"] = {"x": float(vals[0]), "y": float(vals[1]),
                            "half": float(vals[2]) if len(vals) >= 3 else float((row.get("joint") or {}).get("half") or 32.0),
                            "by": "caller"}
    if range_deg is not None:
        mot = dict(row.get("motion") or {})
        mot.setdefault("kind", "turn")
        mot["range"] = [float(range_deg[0]), float(range_deg[1])]
        row["motion"] = mot
    shadow_rows = []

    resolved_parent = parent_name or _seen_carrier(layers, parts_map, row) or row.get("parent")
    if not resolved_parent or resolved_parent not in layers.names():
        raise ValueError(f"{driver} has no carrier layer {resolved_parent!r} in the set")
    if cover_name and cover_name not in (driver, resolved_parent):
        raise ValueError(f"cover must name either {driver!r} or its carrier {resolved_parent!r}.")

    # If `layerfind(apart)` left dangling virtual-group `parent` links (not an actual layer in
    # `layers.names()`) on any row, clear them on the working copy so `layer_move.Stack` never fails.
    valid_layer_names = set(layers.names())
    for prow_any in parts_list:
        if prow_any.get("parent") and prow_any["parent"] not in valid_layer_names:
            prow_any.pop("parent", None)
    if not row.get("joint"):
        raise ValueError(f"{driver} has no joint (`about`)")
    if not (row.get("motion") or {}).get("range"):
        row["motion"] = {"kind": "turn", "range": [-18.0, 18.0]}

    part_rgbs_map = dict(behind_part_rgbs or {})
    if isinstance(behind_parts, dict):
        part_say_map = dict(behind_parts)
    elif isinstance(behind_parts, str) and behind_parts.strip():
        part_say_map = {"*": behind_parts.strip()}
    else:
        part_say_map = {}
    caller_named_parts = {
        k for k in (*part_rgbs_map.keys(), *part_say_map.keys()) if k and k != "*"
    }

    same_subj_set, _unknown_subj_set, _other_subj_set = _subject_membership(
        orig_tree, layers, driver, resolved_parent, caller_named=caller_named_parts
    )
    allowed_receivers = set(same_subj_set)
    ref_half = float((row.get("joint") or {}).get("half") or 32.0)

    # Respect `orig_tree` front/behind declarations when `driver` (e.g. from single-round `layerise`)
    # sits below same-subject layers it is explicitly declared `over`, without changing rest pixels
    # or reordering any other layers.
    work_layers = layers.copy()
    orig_parts_all = {r["name"]: r for r in _tree_rows(orig_tree) if isinstance(r, dict) and r.get("name")}
    import layer_order

    moving_names = {driver, *(along_names or ())}
    driver_over = {b for f, b in layer_order.pairs(orig_tree) if f in moving_names}
    behind_same = [
        la for la in work_layers.ordered()
        if la.name in driver_over and la.name in same_subj_set
        and la.name not in (driver, cover_name)
    ]
    if behind_same:
        top_behind_z = max(la.z for la in behind_same)
        if work_layers.get(driver).z < top_behind_z:
            trial = work_layers.copy()
            trial.get(driver).z = top_behind_z + 0.05
            if cover_name == resolved_parent and trial.get(resolved_parent).z <= top_behind_z + 0.05:
                trial.get(resolved_parent).z = top_behind_z + 0.10
            trial.renumber()
            if layer_cleanup.rest_error(trial, layers)["ok"]:
                work_layers = trial

    # If the caller explicitly named `cover_name` (what lies in front covering the other) and layerorder
    # placed them inverted, put them adjacent in the right order without pushing `driver` beneath
    # unrelated intervening layers (e.g. a waist belt or shirt) when raising `cover_name` is safe.
    if shadow == "fixed":
        casts = [part for part in parts_list if part.get("role") == "shadow" and part.get("of") == driver]
        movable = {part["name"] for part in casts
                   if part.get("moved_only") or (part["name"] in valid_layer_names and layers.moved_shadow(layers.get(part["name"])))}
        for part in casts:
            cast = work_layers.get(part["name"]) if part["name"] in valid_layer_names else None
            if cast is not None and layers.rest_shadow(cast):
                if movable:
                    continue                    # its movable partner shows in its place once the thing moves
                part.pop("rest_only", None)     # asked to stay, it is no longer for the resting picture alone
                cast.extra.pop("rest_only", None)
                cast.source.pop("rest_only", None)
            part["shadow_move"] = "stay"
            shadow_rows.append(part["name"])
    if cover_name and cover_name in (driver, resolved_parent):
        ordered_now = work_layers.ordered()
        order_now = [la.name for la in ordered_now]
        d_idx, p_idx = order_now.index(driver), order_now.index(resolved_parent)
        if cover_name == resolved_parent and d_idx > p_idx:
            # Clear stale tucked `made > 0` pixels on `resolved_parent` that overlapped `driver` when
            # `resolved_parent` sat below `driver` (real `made == 0` source conflicts still refuse below).
            cov_la_pre = work_layers.get(resolved_parent)
            if cov_la_pre.made is not None:
                stale_cov = (cov_la_pre.made > 0) & (work_layers.get(driver).alpha > 0)
                if stale_cov.any():
                    cov_la_pre.rgba[stale_cov] = 0
                    cov_la_pre.made[stale_cov] = 0
                    cov_la_pre.completed = cov_la_pre.made > 0
            p_mask = cov_la_pre.alpha > 0
            between = ordered_now[p_idx + 1:d_idx]
            overlaps_between = any(((la.alpha > 0) & p_mask).any() for la in between if la.visible)
            if not overlaps_between:
                work_layers.get(resolved_parent).z = work_layers.get(driver).z + 0.05
            else:
                work_layers.get(driver).z = work_layers.get(resolved_parent).z - 0.05
            work_layers.renumber()
        elif cover_name == driver and d_idx < p_idx:
            cov_la_pre = work_layers.get(driver)
            if cov_la_pre.made is not None:
                stale_cov = (cov_la_pre.made > 0) & (work_layers.get(resolved_parent).alpha > 0)
                if stale_cov.any():
                    cov_la_pre.rgba[stale_cov] = 0
                    cov_la_pre.made[stale_cov] = 0
                    cov_la_pre.completed = cov_la_pre.made > 0
            work_layers.get(driver).z = work_layers.get(resolved_parent).z + 0.05
            work_layers.renumber()

    order_names = [la.name for la in work_layers.ordered()]
    if order_names != [la.name for la in layers.ordered()] and not layer_cleanup.rest_error(work_layers, layers)["ok"]:
        raise ValueError(f"Putting the cover {cover_name!r} in front would change the resting picture. Check the outlines and layer order.")
    front = order_names.index(driver) > order_names.index(resolved_parent)
    target_layer = resolved_parent if front else driver
    cover_layer = driver if front else resolved_parent
    jk = joint_kind or classify_joint_kind(work_layers, work_tree, driver, parent_name=resolved_parent)["kind"]

    work_layers.tree = work_tree
    dest_p = Path(dest) if dest is not None else None
    cand_dir = (dest_p / "candidates") if dest_p is not None else None
    cand_index: dict[str, list[dict]] = {}
    failed_drafts: dict[str, list[dict]] = {}           # by removal: the asks whose model failed

    def no_draft(name, res):
        if rows := res.get("failed_drafts"):
            failed_drafts[name] = rows

    if dest_p is not None:
        dest_p.mkdir(parents=True, exist_ok=True)

    src_rgb_u8 = (np.asarray(source_rgb, dtype=np.uint8)[..., :3]
                  if source_rgb is not None else work_layers.composite()[..., :3])
    seeds = (int(seed), int(seed) + 12)
    cover_words = None if jk == "divided" else cover_say if cover_say is not None else prompt
    removals = removal_names(cover_words, behind_say if behind_rgb is None else None, behind_parts, opening_say)
    if drafts and removals:
        removal_drafts.of(drafts, None, removals)       # says before any drawing what it cannot place

    def asked(place):
        return removal_drafts.of(drafts, place if place in removals else "*", removals) if drafts else None

    pick_map = pick if isinstance(pick, dict) else ({"cover": pick, "behind": pick, "opening": pick} if pick is not None else {})

    moving_words, moving_mask, moving_items = _moving_piece_inventory(
        work_layers, orig_tree, driver, along_names=along_names, piece_masks=piece_masks
    )
    extra_piece_words = [pw for nm, pw, _pm in moving_items if nm != driver]
    d_mask_rest = moving_mask if moving_mask.any() else (work_layers.get(driver).alpha >= 128)
    # Only pixels of the moving piece actually visible in `src_rgb` (not tucked beneath a higher
    # covering layer like a cuff or skirt at rest) belong to the removal target and gone check.
    covered_above = _covered_at_rest_mask(work_layers, driver)
    d_mask_vis = d_mask_rest & (~covered_above)
    if not d_mask_vis.any():
        d_mask_vis = d_mask_rest
    moving_items_vis = [
        (nm, pw, (pm & (~covered_above)) if (pm & (~covered_above)).any() else pm)
        for nm, pw, pm in moving_items
    ]

    # Identify covered same-subject layers (and any standalone unknown-ownership layers to ask about)
    unknown_covered: list[str] = []
    subj_below = covered_subject_layers(
        work_layers, work_tree, driver,
        parent_name=resolved_parent, orig_tree=orig_tree,
        caller_named=caller_named_parts, unknown_out=unknown_covered, step=step,
    )
    allowed_receivers |= set(subj_below)
    questions = [
        f"Layer {uname!r} lies behind {driver!r} in its sweep, and the tree does not say whether it belongs to the same subject; left untouched. Name it in behind_parts if it should be completed."
        for uname in unknown_covered
    ]
    part_behind_info: dict = {
        "covered_subject_layers": list(subj_below),
        "unknown_subject_layers": list(unknown_covered),
        "questions": questions,
        "completed": {},
        "needs_part_behind": [],
    }

    # 1. ONE draft removing ONLY the moving piece (`driver` + `along` + owned held items) from the original
    #    picture, then ONE search of same-subject words on that draft via `layer_rounds.lift`:
    #    - Inside the figure's outline in the draft: newly visible pixels go to the same-subject layer they
    #      belong to in the draft, and unclaimed pixels go to the figure's layer directly behind `driver` (never scene).
    #    - Outside the figure's outline in the draft: ground (`scene`) takes newly visible background pixels.
    lifted_layers = work_layers.copy()
    out_behind_rgb = src_rgb_u8
    behind_info = {"status": "supplied" if behind_rgb is not None else "not requested"}
    lift_rep: dict = {"rest_updated": [], "painted_by_layer": {}, "faults": [], "rest_max_diff": 0}
    draft_figure_mask: np.ndarray | None = None
    b_img = np.asarray(behind_rgb, dtype=np.uint8)[..., :3] if behind_rgb is not None else None
    kept, kept_in, kept_runner, since = None, None, None, []
    if emptied is not None and b_img is None:
        kept, kept_in, kept_runner = hidden_drafts.load(
            emptied, driver, work="under", again=hidden_drafts.keeping(runner, dest_p / "work_behind") if redraw and runner and dest_p else None)
        since = hidden_drafts.since(kept_in, layers, src_rgb_u8, driver, now={driver: d_mask_vis})
        behind_say = kept["ask"]["behind_say"]
    beh_spec = _parse_say_spec(behind_say, moving_words, extra_belongs=extra_piece_words)
    if b_img is None and beh_spec is not None and runner is None and emptied is None:
        behind_info = {"status": "not painted", "reason": "The draft behind the moving part is missing."}
    if b_img is None and beh_spec is not None and (runner is not None or emptied is not None):
        parent_m = (work_layers.get(resolved_parent).alpha >= 128) & (~d_mask_vis)
        ask = {"seeds": list(seeds), "behind_say": behind_say, "thing": moving_words, "ref_half": float(ref_half),
               "stays": _word_for_layer(resolved_parent, orig_parts_all), "pieces": [[nm, word] for nm, word, _ in moving_items_vis]}
        asks, thing_m, piece_m = asked("behind"), d_mask_vis, [m for *_, m in moving_items_vis]
        beh_runner, beh_state = runner, None
        if kept is not None:                    # the drawings and their crops follow what they were asked and drawn for
            ask, asks, beh_runner = kept["ask"], kept["drafts"], kept_runner
            covers, marks = hidden_drafts.outlines(kept_in)
            thing_m, parent_m, piece_m = covers[0][1], marks["stays"], [marks[f"piece_{i}"] for i in range(len(ask["pieces"]))]
        if dest_p is not None:
            if kept is not None:
                hidden_drafts.carry(kept_in, dest_p / "work_behind")
            else:
                beh_runner = hidden_drafts.keeping(runner, dest_p / "work_behind")
                hidden_drafts.stand(dest_p / "work_behind", layers, driver, src_rgb_u8, [(driver, d_mask_vis)],
                                    {"stays": parent_m, **{f"piece_{i}": m for i, m in enumerate(piece_m)}})
        b_res = _drafts(
            src_rgb_u8, thing_m, beh_spec,
            target_label=ask["thing"], piece_items=[(nm, word, m) for (nm, word), m in zip(ask["pieces"], piece_m)],
            neighbours=[{"name": ask["stays"], "mask": parent_m}] if parent_m.any() else None,
            ref_half=ask["ref_half"], seeds=tuple(ask["seeds"]), runner=beh_runner,
            stage=(dest_p / "work_behind") if dest_p else None,
            priority=2, way="both", drafts=asks,
        )
        no_draft("behind", b_res)
        if dest_p is not None:
            beh_state = hidden_drafts.note(dest_p / "work_behind", driver, work="under", asked={
                "ask": ask, "drafts": asks, **({"failed_drafts": failed_drafts["behind"]} if "behind" in failed_drafts else {})})
        if cand_dir is not None:
            cand_index["behind"] = _save_fill_candidates(b_res.get("candidates") or [], cand_dir, "behind", src_rgb_u8)
        beh_kept = {"candidates_sheet": "candidates/behind_sheet.png" if cand_dir and b_res.get("candidates") else None,
                    "candidates": [c["id"] for c in b_res.get("candidates") or ()], **({"peel_state": str(beh_state)} if beh_state else {}),
                    **({"notes": since} if since else {})}
        if stop_at == "drafts" and (b_res.get("candidates") or "behind" in failed_drafts):
            if cand_dir:
                (cand_dir / "index.json").write_text(json.dumps(cand_index, indent=2), encoding="utf-8")
            return layers, {**({"failed_drafts": failed_drafts} if failed_drafts else {}),
                            "behind": {"status": "choose", **beh_kept, **({"failed_drafts": failed_drafts["behind"]} if "behind" in failed_drafts else {}),
                                       "not_looked_at": True}}
        chosen_b, b_unwatched = _pick_fill_candidate(b_res, pick=pick_map.get("behind"))
        behind_info = {
            "status": "ok" if chosen_b else b_res.get("status"),
            "reason": b_res.get("reason"),
            "chosen_id": chosen_b.get("id") if chosen_b else None,
            "chosen_mode": chosen_b.get("mode") if chosen_b else None,
            "chosen_seed": chosen_b.get("seed") if chosen_b else None,
            "not_looked_at": b_unwatched or pick_map.get("behind") is None,
            **({"taken_because": taken_because(b_res["candidates"], chosen_b)} if chosen_b and pick_map.get("behind") is None else {}),
            **(beh_kept if chosen_b else {}),
            "prompt": b_res.get("prompt") or b_res.get("prompt_used"),
        }
        if chosen_b and (chosen_b.get("mask") is not None or chosen_b.get("patch_mask") is not None):
            b_img = layer_fill_shared.pick_candidate(b_res, chosen_b["id"], source=src_rgb_u8)["image"]
        else:
            b_img = _cand_full_image(chosen_b, src_rgb_u8)

    if b_img is not None and b_img.shape[:2] != src_rgb_u8.shape[:2]:
        raise ValueError("The chosen behind draft must have the same size as the layered picture.")
    if b_img is not None:
        b_img = _plate_rgb(b_img, src_rgb_u8.shape[:2])
        behind_info.update(removal=_check_pieces_gone(
            src_rgb_u8, b_img, moving_items_vis, d_mask_vis, moving_words, ref_half=ref_half
        ))
        lifted_layers, out_behind_rgb, lift_rep = _lift_limb_with_rounds(
            work_layers, work_tree, src_rgb_u8, b_img, driver,
            seed=int(behind_info.get("chosen_seed") or seed),
            chosen_id=behind_info.get("chosen_id"),
            engine="layer_fill_shared" if beh_spec is not None else "supplied",
            allowed_receivers=allowed_receivers,
            orig_tree=orig_tree,
            parent_name=resolved_parent,
            moving_mask=d_mask_vis,
            ref_half=ref_half,
            search_fn=search_fn,
            cut_with=(resolved_parent, ref_half) if jk == "divided" else None,
        )
        draft_figure_mask = lift_rep.pop("draft_figure_mask", None)
        # Preserve any new layer rows created by `layer_rounds.lift` (e.g. a newly revealed sub-part)
        # so `work_tree` and `lifted_layers.names()` stay 100% in sync.
        known_tree_names = {r["name"] for r in _tree_rows(work_tree) if isinstance(r, dict) and r.get("name")}
        for prow in _tree_rows(lifted_layers.tree):
            if isinstance(prow, dict) and prow.get("name") and prow["name"] not in known_tree_names and prow["name"] in lifted_layers.names():
                work_tree["parts"].append(copy.deepcopy(prow))
                known_tree_names.add(prow["name"])
        for lname in lifted_layers.names():
            if lname not in known_tree_names:
                la_new = lifted_layers.get(lname)
                role_new = "scene" if la_new.role == "background" else (la_new.role if la_new.role in ("shadow", "effect") else "object")
                work_tree["parts"].append({"name": lname, "role": role_new, **({"id": la_new.id} if la_new.id else {})})
                known_tree_names.add(lname)
        lifted_layers.tree = work_tree
        if dest_p is not None:
            Image.fromarray(out_behind_rgb).save(dest_p / "behind.png")
    else:
        orig_parts_map = {r["name"]: r for r in _tree_rows(orig_tree) if isinstance(r, dict) and r.get("name")}
        draft_figure_mask = _figure_outline_in_draft(
            work_layers, orig_parts_map, allowed_receivers, driver, d_mask_rest, []
        )

    # 1b. Optional caller exception (`behind_parts` / `behind_part_rgbs`): override a single explicitly
    #     named layer with its own draft/plate when the caller asks for one (no multi-LayerSet cache).
    near_r = _part_px(0.15, ref_half, lo=1)
    override_names = [n for n in subj_below if (n in part_rgbs_map or "*" in part_rgbs_map or n in part_say_map or "*" in part_say_map)]
    for sub_name in override_names:
        p_rgb = part_rgbs_map.get(sub_name, part_rgbs_map.get("*"))
        p_say_raw = part_say_map.get(sub_name, part_say_map.get("*"))
        p_seed_used = seed
        p_cid = None
        p_eng = "supplied"
        if p_rgb is None and p_say_raw is not None and runner is not None:
            p_spec = _parse_say_spec(p_say_raw, moving_words, extra_belongs=extra_piece_words)
            if p_spec is not None:
                p_res = _drafts(
                    src_rgb_u8, d_mask_rest, p_spec,
                    target_label=moving_words, piece_items=moving_items,
                    ref_half=ref_half, seeds=seeds, runner=runner,
                    stage=(dest_p / f"work_part_{sub_name}") if dest_p else None,
                    priority=2, drafts=asked(sub_name),
                )
                no_draft(sub_name, p_res)
                if cand_dir is not None:
                    cand_index[f"part_{sub_name}"] = _save_fill_candidates(
                        p_res.get("candidates") or [], cand_dir, f"part_{sub_name}", src_rgb_u8
                    )
                chosen_p, p_unw = _pick_fill_candidate(p_res, pick=pick_map.get(sub_name, pick_map.get("parts")))
                p_rgb = _cand_full_image(chosen_p, src_rgb_u8)
                p_seed_used = int((chosen_p or {}).get("seed") or seed)
                p_cid = (chosen_p or {}).get("id")
                p_eng = "layer_fill_shared"
                part_behind_info["completed"][sub_name] = {
                    "chosen_id": p_cid, "not_looked_at": p_unw, "status": p_res.get("status"),
                }
        if p_rgb is not None:
            p_rgb = _plate_rgb(p_rgb, src_rgb_u8.shape[:2])
            removal = _check_pieces_gone(src_rgb_u8, p_rgb, moving_items, d_mask_rest, moving_words, ref_half=ref_half)
            pl_ls, _, _ = _lift_limb_with_rounds(
                work_layers, work_tree, src_rgb_u8, p_rgb, driver,
                seed=p_seed_used, chosen_id=p_cid, engine=p_eng,
                allowed_receivers=allowed_receivers, orig_tree=orig_tree,
                parent_name=resolved_parent, moving_mask=d_mask_rest, ref_half=ref_half,
            )
            src_sub = pl_ls.get(sub_name)
            dst_sub = lifted_layers.get(sub_name)
            dst_sub.rgba = src_sub.rgba.copy()
            dst_sub.made = src_sub.made.copy() if src_sub.made is not None else None
            dst_sub.completed = src_sub.completed.copy() if src_sub.completed is not None else None
            dst_sub.ways = copy.deepcopy(src_sub.ways)
            near_sub = ndimage.binary_dilation(work_layers.get(sub_name).alpha >= 128, iterations=near_r)
            lifted_layers.get(driver).rgba[near_sub] = pl_ls.get(driver).rgba[near_sub]
            if sub_name not in lift_rep["rest_updated"]:
                lift_rep["rest_updated"].append(sub_name)
            completed = part_behind_info["completed"].setdefault(sub_name, {"chosen_id": p_cid, "engine": p_eng})
            completed["removal"] = removal
            if removal.get("gone") is not True:
                part_behind_info["needs_part_behind"].append(sub_name)

    if dest_p is not None:
        render_alone_sheet(lifted_layers, driver, resolved_parent).save(dest_p / "alone.png")

    # 2. Opening interior behind both parts (when requested via `opening_say` or supplied `opening_rgba`)
    op_rgba = opening_rgba
    op_info: dict = {}
    op_spec = _parse_say_spec(opening_say, moving_words, extra_belongs=extra_piece_words)
    if op_rgba is None and op_spec is not None and runner is not None:
        op_mask = lifted_layers.get(driver).alpha >= 128
        op_res = _drafts(
            src_rgb_u8, op_mask,
            {**op_spec, "behind": op_spec["behind"] or "dark inside of the opening"},
            target_label=moving_words, piece_items=moving_items,
            ref_half=ref_half, seeds=seeds, runner=runner,
            stage=(dest_p / "work_opening") if dest_p else None,
            priority=2, drafts=asked("opening"),
        )
        no_draft("opening", op_res)
        if cand_dir is not None:
            cand_index["opening"] = _save_fill_candidates(op_res.get("candidates") or [], cand_dir, "opening", src_rgb_u8)
        chosen_op, op_unwatched = _pick_fill_candidate(op_res, pick=pick_map.get("opening"))
        op_info = {"status": op_res.get("status"), "chosen_id": chosen_op.get("id") if chosen_op else None,
                   "not_looked_at": op_unwatched}
        op_img = _cand_full_image(chosen_op, src_rgb_u8)
        if op_img is not None:
            op_rgba = build_opening_from_draft(
                lifted_layers, work_tree, driver, op_img,
                parent_name=resolved_parent,
            )

    # 3. Joint-specific hidden end: Type B (`divided`) or Type A (`cover`)
    paint_info: dict = {}
    if jk == "divided":
        hidden, app_rep = apply_divided_surface(
            lifted_layers, work_tree, driver, parent_name=resolved_parent,
            opening_rgba=op_rgba, step=step,
        )
    else:
        d_rgb = draft_rgb
        c_alpha = cutout_alpha
        align_source = src_rgb_u8
        cov_words = moving_words if cover_layer == driver else cover_layer.replace("_", " ")
        cov_extra = extra_piece_words if cover_layer == driver else ()
        cov_items = moving_items if cover_layer == driver else [(cover_layer, cov_words, lifted_layers.get(cover_layer).alpha >= 128)]
        cov_spec = _parse_say_spec(cover_say if cover_say is not None else prompt, cov_words, extra_belongs=cov_extra)
        if d_rgb is None and cov_spec is not None and runner is not None:
            cov_mask = moving_mask if (cover_layer == driver and moving_mask.any()) else (lifted_layers.get(cover_layer).alpha >= 128)
            tgt_m = lifted_layers.get(target_layer).alpha >= 128
            tgt_w = _word_for_layer(target_layer, orig_parts_all)
            cov_stays = [{"name": tgt_w, "mask": tgt_m}] if tgt_m.any() else None
            cov_res = _drafts(
                src_rgb_u8, cov_mask, cov_spec,
                target_label=cov_words, piece_items=cov_items,
                neighbours=cov_stays,
                ref_half=ref_half, seeds=seeds, runner=runner,
                stage=(dest_p / "work_cover") if dest_p else None,
                priority=2, drafts=asked("cover"),
            )
            no_draft("cover", cov_res)
            if cand_dir is not None:
                cand_index["cover"] = _save_fill_candidates(cov_res.get("candidates") or [], cand_dir, "cover", src_rgb_u8)
            chosen_cov, cov_unwatched = _pick_fill_candidate(cov_res, pick=pick_map.get("cover"))
            paint_info = {
                "status": cov_res.get("status"),
                "chosen_id": chosen_cov.get("id") if chosen_cov else None,
                "not_looked_at": cov_unwatched,
            }
            cov_img = _cand_full_image(chosen_cov, src_rgb_u8)
            if cov_img is not None:
                d_rgb = cov_img
                if chosen_cov.get("image") is not None or chosen_cov.get("patch") is not None:
                    align_source = None  # Shared fill already joined this candidate to the source.
                if c_alpha is None:
                    cbox = tight_cut_box(lifted_layers, work_tree, driver, parent_name=resolved_parent)
                    x0, y0, x1, y1 = cbox
                    crop_rgb = d_rgb[y0:y1, x0:x1]
                    if cutout_second_look:
                        dev = os.environ.get("ARTPIPE_GPU_DEVICE", "auto")
                        a_crop, dm_info = extract_outline(
                            crop_rgb,
                            zoom=False,
                            device=dev,
                            use_broker=True,
                        )
                        paint_info["cutout"] = {"engines": dm_info.get("engines"), "agree_share": dm_info.get("agree_share")}
                        c_alpha = place_cutout_on_canvas(a_crop, cbox, (lifted_layers.height, lifted_layers.width))
                    else:
                        c_alpha = np.full((lifted_layers.height, lifted_layers.width), 255, dtype=np.uint8)

        if d_rgb is not None and c_alpha is not None:
            hidden, app_rep = apply_cover_candidate(
                lifted_layers, work_tree, driver, draft_rgb=d_rgb, cutout_alpha=c_alpha,
                source_rgb=align_source, parent_name=resolved_parent, step=step,
            )
            if op_rgba is not None:
                hidden, op_app = apply_opening_layer(
                    lifted_layers, hidden, work_tree, driver, opening_rgba=op_rgba, parent_name=resolved_parent,
                )
                app_rep["opening_px"] = op_app["opening_px"]
        else:
            hidden = lifted_layers.copy()
            app_rep = {}
            paint_info = {
                "way": "not painted",
                "not_painted": True,
                "reason": "cover joint requires cover-removed draft from layer_fill_shared",
            }
            if op_rgba is not None:
                hidden, op_app = apply_opening_layer(
                    lifted_layers, hidden, work_tree, driver, opening_rgba=op_rgba, parent_name=resolved_parent,
                )
                app_rep["opening_px"] = op_app["opening_px"]

    # Guarantee final rest composite stays <= REST_MAX_DIFF against BOTH `work_layers` and `source_rgb`
    if int(layer_cleanup.rest_error(hidden, work_layers)["max"]) > REST_MAX_DIFF:
        hidden, _ = hide(work_layers, hidden, max_diff=REST_MAX_DIFF)
    if source_rgb is not None and layer_cleanup.rest_error(work_layers, src_rgb_u8)["ok"]:
        if int(layer_cleanup.rest_error(hidden, src_rgb_u8)["max"]) > REST_MAX_DIFF:
            layer_cleanup.restore_exact(hidden, src_rgb_u8, tolerance=0.5)

    # Clean generated-pixel records only on layers this joint touched.
    def _layer_changed(la_a, la_b) -> bool:
        if np.any(la_a.rgba != la_b.rgba):
            return True
        if (la_a.made is None) != (la_b.made is None):
            return True
        if la_a.made is not None and np.any(la_a.made != la_b.made):
            return True
        if (la_a.completed is None) != (la_b.completed is None):
            return True
        if la_a.completed is not None and np.any(la_a.completed != la_b.completed):
            return True
        return False

    actually_touched = [
        la.name for la in hidden.ordered()
        if la.name not in work_layers.names() or _layer_changed(la, work_layers.get(la.name))
    ]
    layer_rounds._only_hidden(hidden, names=set(actually_touched))
    hidden.tree = work_tree
    seams = layer_cleanup.underlap_paint(hidden, names={*actually_touched, *allowed_receivers, driver, resolved_parent})
    if b_img is not None:
        take = layer_rounds.lay_behind(hidden, src_rgb_u8, b_img, [driver], seam=seam, joined=behind_rgb is None,
                                       receivers=set(lift_rep.get("painted_by_layer", ())) - part_behind_info["completed"].keys())
        for name in take.get("changed", ()):
            if name not in actually_touched:
                actually_touched.append(name)
        lift_rep["draft_lift"] = {k: v for k, v in take.items() if k not in ("mask", "changed")}
    all_rest_updated = list(dict.fromkeys([*(lift_rep.get("rest_updated") or ()), *actually_touched, *shadow_rows, *seams]))
    notes = audit(work_layers, hidden, work_tree, driver, step=step, parent_name=resolved_parent, joint_kind=jk)
    fig_check = check_figure_interior_at_ends(hidden, work_tree, driver, draft_figure_mask, orig_tree=orig_tree)
    notes["figure_interior"] = fig_check
    if fig_check.get("notes"):
        notes["notes"].extend(fig_check["notes"])

    # 4. Save 1:1 native-pixel ends (`ends.png`), 200% magenta alone check (`alone_magenta_200.png`),
    #    small overview (`turn.png`), looping WebP (`turn.webp`), and 1:1 candidates
    ends_info: dict = {}
    if dest_p is not None:
        jbox = _joint_crop_box(hidden, work_tree, driver)
        render_alone_sheet(hidden, driver, resolved_parent, ground=GROUNDS["magenta"], box=jbox, zoom=2).save(dest_p / "alone_magenta_200.png")
        ends_info = render_ends_1to1(
            hidden, work_tree, driver, resolved_parent, out_behind_rgb,
            dest_p / "ends.png", box=jbox, figure_interior=fig_check,
        )
        render_turning_sheet_and_webp(
            hidden, work_tree, driver, resolved_parent, out_behind_rgb,
            dest_p / "turn.png", dest_p / "turn.webp",
        )
        if cand_index and cand_dir is not None:
            (cand_dir / "index.json").write_text(json.dumps(cand_index, indent=2), encoding="utf-8")

    out_report = {
        "shape": {"target_layer": target_layer, "parent_layer": resolved_parent, "joint_kind": jk},
        "lift": lift_rep,
        "rest_updated": all_rest_updated,
        "part_behind": part_behind_info,
        "apply": app_rep,
        "paint": paint_info,
        "opening": op_info,
        "behind": behind_info,
        "ends_1to1": ends_info,
        "shadow_mode": shadow,
        "audit": notes,
        **({"failed_drafts": failed_drafts} if failed_drafts else {}),
    }
    return hidden, out_report


def to_assembly_rows(source_layers: layerset.LayerSet, layers: layerset.LayerSet,
                     tree: dict, driver: str, *, apply_report: dict | None = None,
                     audit_report: dict | None = None) -> list[dict]:
    """Package under-painted layers as back-to-front rows for `layer_build.assemble` (no blanks/commas in names)."""
    part_map = {r["name"]: r for r in _tree_rows(tree)}
    rows = []
    for la in layers.ordered():
        clean_name = la.name.replace(",", "_").replace(" ", "_")
        spec = dict(part_map.get(la.name, {}))
        spec["name"] = clean_name
        if spec.get("parent"):
            spec["parent"] = str(spec["parent"]).replace(",", "_").replace(" ", "_")
        spec.setdefault("role", la.role or "part")
        row = {**spec, "rgba": la.rgba.copy(), "whole": la.alpha >= 128}
        if la.made is not None and la.made.any():
            row["made"] = la.made.copy()
        if la.ways:
            row["ways"] = copy.deepcopy(la.ways)
        if apply_report and la.name == apply_report.get("target_layer"):
            row["facts"] = {
                "joint_kind": apply_report.get("joint_kind"),
                "driver": driver,
                "painted_px": int(apply_report.get("painted_px") or 0),
                "rest_max_diff": int((audit_report or apply_report).get("rest_max_diff", 0)),
            }
        rows.append(row)
    return rows


def _inside(mask):
    return ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]


def _round(mask, points, margin):
    """Slices of the box that holds `mask` (bool) and the `points` [x, y], with `margin` px round it. A limb is a small part of its picture."""
    ys, xs = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    xs, ys = ([*map(int, at[[0, -1][:len(at)]]), *(int(p[k]) for p in points)] for k, at in enumerate((xs, ys)))
    margin = math.ceil(margin) + 1
    return tuple(slice(max(0, min(at) - margin), max(at) + 1 + margin) for at in (ys, xs))


def limb_centre(rgba, pivot):
    """([x, y], room in px or None): the middle of the limb beside `pivot`, where a round end fits. A turning point set by eye lies nearer to one side."""
    root = rgba[..., 3] >= 128
    pivot = [min(max(int(round(v)), 0), size - 1) for v, size in zip(pivot, root.shape[::-1])]
    win = _round(root, [pivot], 1)
    root, corner = root[win], [win[1].start, win[0].start]
    pivot = [v - at for v, at in zip(pivot, corner)]
    _, half = _limb_axis_and_width(root, pivot, 32)
    yy, xx = np.ogrid[:root.shape[0], :root.shape[1]]
    away = np.hypot(xx-pivot[0], yy-pivot[1])
    inside = _inside(root)
    room = np.where(away <= half/2, inside - away/4, -1)
    y, x = np.unravel_index(np.argmax(room), room.shape)
    if room[y, x] < 4:
        return [v + at for v, at in zip(pivot, corner)], None
    # The round end parts the shoulder from the limb only where it touches both sides, so it moves to the middle between them.
    (ax, ay), _ = _limb_axis_and_width(root, (x, y), inside[y, x])
    step = np.arange(-round(half), round(half)+1)
    at = np.rint(np.c_[y + step*ax, x - step*ay]).astype(int)
    at = at[((at >= 0) & (at < root.shape)).all(axis=1)]
    across = inside[at[:, 0], at[:, 1]]
    zero = np.flatnonzero((at == (y, x)).all(axis=1))[0]
    first, last = zero, zero
    while first and across[first-1] > 0:
        first -= 1
    while last < len(at)-1 and across[last+1] > 0:
        last += 1
    y, x = at[first + np.argmax(across[first:last+1])]
    return [int(x) + corner[0], int(y) + corner[1]], float(inside[y, x])


def closed_spots(body, limb, least):
    """Boxes [x0, y0, x1, y1] of the spots closed in by `body` (bool) and `limb` (bool) that belong to neither, from `least` px on, the largest first."""
    ids, count = ndimage.label(ndimage.binary_fill_holes(body | limb) & ~body & ~limb)
    size = np.bincount(ids.ravel(), minlength=count + 1)
    at = ndimage.find_objects(ids)
    return [[at[k - 1][1].start, at[k - 1][0].start, at[k - 1][1].stop, at[k - 1][0].stop]
            for k in np.argsort(-size[1:], kind="stable") + 1 if count and size[k] >= least]


def width_at(limb, pivot):
    """([x, y], px): the place of `limb` (bool) nearest to `pivot`, and how wide the limb is there: the widest disc within it that covers that place."""
    deep = ndimage.distance_transform_edt(np.pad(limb, 1))[1:-1, 1:-1][limb]
    paint = np.argwhere(limb)[:, ::-1].astype(float)
    at = paint[np.argmin(np.hypot(*(paint - pivot).T))]
    return at, 2*float(deep[deep >= np.hypot(*(paint - at).T)].max())


def turning_point(limb, pivot, body):
    """{middle, radius, way, sides, start, off, width} or None: the widest disc beside `pivot` that touches both sides of `limb` (bool), the unit vector `way`
    along which the limb leaves, the nearest point of either side, and where a bend starts. A side is the outline of the figure, or the edge of the limb where
    it lies on `body` (bool). The edge where the limb was cut off its body, behind the disc, is none: there the cloth goes on.
    None also where the limb is too short for a line to bend along, and where no such disc lies nearer to the limb's place beside `pivot` than the limb is
    wide there (`width`). `off` is how far `middle` lies from `pivot`."""
    if not limb.any():
        return None
    given = np.asarray(pivot, float)
    pivot = np.array([min(max(float(v), 0), size - 1) for v, size in zip(pivot, limb.shape[::-1])])
    at, width = width_at(limb, pivot)
    found = _turning_point(limb, pivot, body)
    if not found or np.hypot(*(found["middle"] - at)) > width:
        # From beside the limb or from its edge no joint may be in sight. Then it is looked for from the nearest place within, but not in another part of the limb.
        firm = np.argwhere(ndimage.distance_transform_edt(np.pad(limb, 1))[1:-1, 1:-1] >= 4)[:, ::-1].astype(float)
        far = np.hypot(*(firm - at).T)
        found = _turning_point(limb, firm[np.argmin(np.hypot(*(firm - pivot).T))], body) if (far <= width).any() else None
    if not found or np.hypot(*(found["middle"] - at)) > width:
        return None
    return {**found, "off": float(np.hypot(*(found["middle"] - given))), "width": width}


def _turning_point(limb, pivot, body):
    paint = np.argwhere(limb)[:, ::-1].astype(float)
    if not len(paint):
        return None

    def beside(mask):
        wide = np.pad(mask, 1)
        return wide[:-2, 1:-1] | wide[2:, 1:-1] | wide[1:-1, :-2] | wide[1:-1, 2:]

    figure = limb | body
    outline = figure & (beside(~figure) | ~ndimage.binary_erosion(np.ones_like(figure)))
    seam = limb & beside(body & ~limb) & ~outline
    walls = np.r_[np.argwhere(outline), np.argwhere(seam)][:, ::-1].astype(float)
    on_seam = np.arange(len(walls)) >= int(outline.sum())
    way, half = _limb_axis_and_width(limb, pivot, 32)
    off_limb = ndimage.distance_transform_edt(~limb)

    def sides(at):
        """(distance, point) of the nearest wall on either side of the way"""
        v = walls - at
        far = np.maximum(np.hypot(*v.T), 1e-6)
        wall = ~(on_seam & (v @ way / far < -.35))
        across = (v @ [-way[1], way[0]]) / far
        out = []
        for part in (across > .2, across < -.2):
            k = np.flatnonzero(wall & part)
            if not len(k):
                out.append((np.inf, None))
                continue
            near = float(far[k].min())
            free = k[~on_seam[k]]                # the outline of the figure ends a side sooner than an edge upon the body
            free = free[far[free] <= 1.5*near] if len(free) else free
            k = free if len(free) else k
            out.append((near, walls[k[np.argmin(far[k])]]))
        return out

    middle, radius, touch = pivot, half, []
    for _ in range(4):
        aside = np.array([-way[1], way[0]])
        best = None
        for step in np.arange(-1.5*half, 1.5*half + 1):
            at = pivot + step*aside
            x, y = np.rint(at).astype(int)
            if not (0 <= x < limb.shape[1] and 0 <= y < limb.shape[0] and figure[y, x]) or off_limb[y, x] > max(2, half/4):
                continue                # a broad body has the widest places, but the joint is one of the limb
            found = sides(at)
            room = min(found[0][0], found[1][0])
            if np.isfinite(max(found[0][0], found[1][0])) and (best is None or room - abs(step)/8 > best[0]):
                best = room - abs(step)/8, at, room, [f[1] for f in found]
        if best is None or best[2] < 4:
            return None
        _, middle, radius, touch = best
        ring = paint - middle
        far = np.hypot(*ring.T)
        ring = ring[(far > radius) & (far <= 2*radius)]
        if not len(ring):
            return None
        turned = ring.mean(axis=0)
        turned /= max(np.linalg.norm(turned), 1e-6)
        done, way = turned @ way > .999, turned
        if done:
            break
    # The sides are found close by, where a bent forearm does not turn the way. The bend itself follows more of the limb.
    ring = paint - middle
    far = np.hypot(*ring.T)
    # It is the way through the limb that counts, so that a forearm folded back beside the shoulder does not pull it over.
    reached, inside = np.zeros_like(limb), limb | (np.hypot(*np.ogrid[-middle[1]:limb.shape[0] - middle[1] - .5, -middle[0]:limb.shape[1] - middle[0] - .5]) <= radius)
    reached[tuple(np.rint(middle[::-1]).astype(int))] = True
    square = np.ones((3, 3), bool)
    for step in range(round(3*radius)):                        # a square and two crosses in turn grow round enough
        reached = ndimage.binary_dilation(reached, square if step % 5 in (0, 2) else None, mask=inside)
    along = reached[tuple(np.rint(paint[:, ::-1]).astype(int).T)]
    longer = ring[(far > radius) & (far <= 3*radius) & along]
    if not len(longer):                 # so short that the limb ends within the disc or does not hang together with it
        return None
    longer = longer.mean(axis=0)
    way = longer / max(np.linalg.norm(longer), 1e-6)
    # Where the armhole reaches the outline of the figure the paint has to stay, so the bend starts no sooner.
    ends = np.argwhere(seam & ndimage.binary_dilation(~figure, iterations=3))[:, ::-1]
    ahead = (ends - middle) @ way
    ahead = ahead[(ahead > 0) & (ahead <= 2*radius)]
    for far in [*np.sort(ahead)[::-1], 0]:                      # that far on, a crooked limb may lie beside its way already
        if bend_line(limb, middle + way*far, way):
            return dict(middle=middle, radius=radius, way=way, sides=touch, start=middle + way*far)
    return None


def bend_line(limb, start, way):
    """[[x, y], [x, y]] or None: the stretch over which the turn of `limb` (bool) grows from nothing to its whole, from `start` along its
    way. None where the limb ends sooner than the shortest stretch. Its length follows the width of the limb there, so that the inner side is pressed and never folds."""
    aside = np.array([-way[1], way[0]])

    def on_limb(at):
        x, y = np.rint(at).astype(int)
        return 0 <= x < limb.shape[1] and 0 <= y < limb.shape[0] and limb[y, x]

    def half_width(at):
        out = 0
        for sign in (1, -1):
            n = 0
            while on_limb(at + sign*(n + 1)*aside):
                n += 1
            out += n
        return out / 2

    reach = 8.
    while True:
        end = np.asarray(start, float) + reach*np.asarray(way)
        if not on_limb(end):
            if reach == 8:
                return None
            break
        if reach >= 1.5*half_width(end):
            break
        reach += 1
    return [[round(float(v), 1) for v in at] for at in (start, end)]


def back_beside(limb, line):
    """(bool, [[x, y], ...] or None): what of `limb` (bool) lies before the end of the bend `line` and hangs on its start, and the middle of
    the limb past the bend where that comes back beside it, as the forearm and hand of a bent arm do. They turn whole."""
    import layer_motion

    start, end = (np.asarray(at, float) for at in line)
    length = max(np.linalg.norm(end - start), 1e-6)
    way = (end - start) / length
    yy, xx = np.mgrid[:limb.shape[0], :limb.shape[1]]
    before = limb & ((xx - end[0])*way[0] + (yy - end[1])*way[1] <= 0)
    # The way through the limb is counted on cells, a dozen to the bend.
    cell = max(1, int(length / 12))
    h, w = (n // cell for n in limb.shape)
    small = limb[:h*cell, :w*cell].reshape(h, cell, w, cell).mean(axis=(1, 3)) >= .5
    if not small.any():
        return before, None
    cells = np.argwhere(small)
    centres = (cells[:, ::-1] + .5)*cell - .5
    reached = np.zeros_like(small)
    reached[tuple(cells[np.argmin(np.hypot(*(centres - end).T))])] = True
    # Behind the end lies the shoulder, and the way on does not lead back through it.
    ahead = (centres - end) @ way
    shut = np.zeros_like(small)
    shut[tuple(cells[(ahead < 0) & (np.hypot(*(centres - start).T) <= length)].T)] = True
    free, middle, band = small & ~shut | reached, [end], []
    square = np.ones((3, 3), bool)

    def over_the_gap(reached):
        """The nearest cell of what hangs on neither the way so far nor the shoulder, as a hand behind a wrist thinner than a cell. In `limb`
        itself it hangs on the way: what lies apart there is another thing."""
        ids, _ = ndimage.label(small & ~reached, square)
        left = small & ~reached & ~np.isin(ids, np.unique(ids[shut & ~reached]))
        if left.any():
            whole, _ = ndimage.label(limb, square)
            on_way = whole[:h*cell, :w*cell][reached.repeat(cell, axis=0).repeat(cell, axis=1)]
            hangs = np.isin(whole, np.setdiff1d(on_way, 0))
            left &= hangs[:h*cell, :w*cell].reshape(h, cell, w, cell).any(axis=(1, 3))
        out = np.zeros_like(left)
        if left.any():
            far = np.where(left, ndimage.distance_transform_edt(~reached), np.inf)
            out[np.unravel_index(np.argmin(far), far.shape)] = True
        return out

    for step in range(h + w):
        grown = ndimage.binary_dilation(reached, square if step % 5 in (0, 2) else None, mask=free)
        if not (new := grown & ~reached).any():
            if not (new := over_the_gap(reached)).any():
                break
            grown = reached | new
        reached = grown
        band.append(np.argwhere(new))
        if len(band) == 6:
            middle.append((np.concatenate(band)[:, ::-1].mean(axis=0) + .5)*cell - .5)
            band = []
    if band:
        middle.append((np.concatenate(band)[:, ::-1].mean(axis=0) + .5)*cell - .5)
    if len(middle) < 2:
        return before, None
    at = np.argwhere(before)[:, ::-1].astype(float)
    came = np.zeros_like(limb)
    came[tuple(np.argwhere(before)[layer_motion.line_distance(at, middle) + 1 < layer_motion.line_distance(at, line)].T)] = True
    if came.sum() < length**2 / 2:                # a rounding of the outline is no hand
        return before, None
    return before & ~came, [[round(float(v), 1) for v in at] for at in middle]


def part_at_joint(rgba, source, body, joint, *, held=None):
    """(limb, still piece): `rgba` parted at `joint` of `turning_point`. The limb keeps the disc and all that lies beyond it, the
    still piece the disc, all that lies on the body's side and a border along the body. Where the disc reaches into `body` (bool) the limb borrows the paint of
    `source`. Paint under a child (`held`, bool) stays the limb's."""
    (x, y), radius, way = joint["middle"], joint["radius"], joint["way"]
    yy, xx = np.ogrid[:body.shape[0], :body.shape[1]]
    away = np.hypot(xx - x, yy - y)
    ahead = (xx - x)*way[0] + (yy - y)*way[1]
    disc = away <= radius + .5
    limb = rgba[..., 3] > 0
    cut = away <= radius + 1.5
    for side in joint["sides"]:                  # where the disc stops short of a side, a straight cut goes on to it
        toward = np.asarray(side) - (x, y)
        far = np.linalg.norm(toward)
        toward = toward / max(far, 1e-6)
        along = (xx - x)*toward[0] + (yy - y)*toward[1]
        cut |= (along >= 0) & (along <= far + 3) & (np.abs((xx - x)*toward[1] - (yy - y)*toward[0]) <= 1.5)
    parts, count = ndimage.label(limb & ~cut)
    beyond = np.zeros_like(limb)
    if count:
        numbers = np.arange(1, count + 1)
        # The arm goes on where the most paint lies along its way.
        beyond = parts == 1 + int(np.argmax(ndimage.sum(np.maximum(ahead, 0) + .01, parts, numbers)))
        near = ndimage.distance_transform_edt(parts == 0, return_distances=False, return_indices=True)
        beyond |= limb & cut & beyond[tuple(near)] & (ahead > 0)
    if held is not None:
        beyond |= held & limb
    moving, still = rgba.copy(), rgba.copy()
    moving[~(beyond | disc)] = 0
    # Along the armhole the bend already moves the paint a little, so a border of it also stays below.
    line = bend_line(limb, joint["start"], way)
    stays, _ = back_beside(limb, line)
    came = limb & ~stays & ((xx - line[1][0])*way[0] + (yy - line[1][1])*way[1] <= 0)      # a hand that comes back up here moves
    armhole = limb & ~came & (ahead <= radius) & (ndimage.distance_transform_edt(~(body & ~limb)) <= max(3, radius/3))
    armhole |= stays & ((xx - joint["start"][0])*way[0] + (yy - joint["start"][1])*way[1] <= 0)      # nothing moves there
    if held is not None:
        armhole &= ~held
    still[~(limb & ~beyond & ~came | disc | armhole)] = 0
    borrow = disc & ~limb & body & (source[..., 3] == 255)
    moving[borrow] = source[borrow]
    return moving, still


def round_front_root(rgba, pivot, body, held=None, most=None):
    """Round only the local body-side root, borrowing opaque paint from the sleeve."""
    far = max(8, round(max(body.shape)/200)) + 3      # the finished body lies beneath, paint from further would only smear
    whole, win = rgba, _round(rgba[..., 3] > 0, [pivot], 2*2.5*32 + far)       # as wide as a limb is measured
    rgba, body, held = rgba[win], body[win], None if held is None else held[win]
    pivot = [pivot[0] - win[1].start, pivot[1] - win[0].start]
    root = rgba[..., 3] >= 128
    axis, half = _limb_axis_and_width(root, pivot, 32)
    yy, xx = np.ogrid[:root.shape[0], :root.shape[1]]
    dx, dy = xx-pivot[0], yy-pivot[1]
    distance = np.hypot(dx, dy)
    if most:                # a sleeve that widens further down measures too broad
        half = min(half, most)
    # The paint around the pivot says little about a sleeve that hangs in folds. The ring beyond the round end does.
    ring = root & (distance > half) & (distance <= 1.5*half)
    if ring.any():
        lead = np.array([np.broadcast_to(dx, root.shape)[ring].mean(), np.broadcast_to(dy, root.shape)[ring].mean()])
        if np.linalg.norm(lead) > .5*half:
            axis = lead / np.linalg.norm(lead)
    proximal = dx * axis[0] + dy * axis[1] < 0
    local = proximal & (distance <= 2*half)
    # What the round end does not part from the rest of the limb, as the elbow of a bent arm, is not its root.
    beyond = ndimage.binary_erosion(root & (distance > half), iterations=max(1, round(half/8)))
    groups, count = ndimage.label(beyond)
    if count:
        along = np.bincount(groups.ravel(), weights=(dx * axis[0] + dy * axis[1]).ravel())
        limb = groups == 1 + np.argmax(along[1:])
        limb = ndimage.binary_dilation(limb, iterations=max(1, round(half/8))+1) & (distance > half)
        local &= ~limb
        # What lies broadly on the limb is a part of it, as the corner of a wide sleeve below the round end.
        cut, count = ndimage.label(local & root & (distance > half))
        if count:
            numbers = np.arange(1, count+1)
            touch = ndimage.sum(ndimage.binary_dilation(limb), cut, numbers)
            size = ndimage.sum(cut > 0, cut, numbers)
            local &= ~np.r_[False, touch >= .5*np.sqrt(size)][cut]
    if held is not None:
        local &= ~held
    alpha = rgba[..., 3].astype(np.float32)/255
    cap = np.clip(half+.5-distance, 0, 1)
    sure = ndimage.binary_erosion(rgba[..., 3] == 255, iterations=2)
    if not sure.any():
        return whole.copy(), half
    gap, nearest = ndimage.distance_transform_edt(~sure, return_indices=True)
    cap *= gap <= far
    # The cap must reach the sleeve across the cut. Extend into the covered
    # part of the disk even where the estimated limb axis cuts across it.
    bridge = body & (cap > alpha)
    local |= bridge if held is None else bridge & ~held
    target = np.where(body, cap, np.minimum(alpha, cap))
    recover = local & (target > alpha)
    rounded = rgba.copy()
    # Sample further into the sleeve as the cap extends away from it. Copying
    # the seam's nearest pixel over a whole radius stretches ink into stripes.
    sy, sx = np.rint(nearest[:, recover] + axis[::-1, None] * gap[recover]).astype(int)
    sy = np.clip(sy, 0, root.shape[0]-1)
    sx = np.clip(sx, 0, root.shape[1]-1)
    rounded[recover, :3] = rgba[tuple(nearest[:, sy, sx])][:, :3]
    rounded[..., 3][local] = np.rint(target[local]*255).astype(np.uint8)
    before = alpha > 0
    after = rounded[..., 3] > 0
    seeds = before & ~proximal
    if held is not None:
        seeds |= before & held
    neighbors = np.ones((3, 3), bool)
    connected = ndimage.binary_propagation(seeds, mask=before, structure=neighbors)
    remaining = ndimage.binary_propagation(seeds & after, mask=after, structure=neighbors)
    # Paint disconnected by the rounded cut stays on the body side.
    rounded[(connected | recover) & after & ~remaining] = 0
    out = whole.copy()
    out[win] = rounded
    return out, half


def down_the_side(middle, half, body):
    """[x, y] of length 1, from the shoulder to the hip: the way that the side of `body` (bool) runs beside the limb at `middle`, to where
    the most of the body lies. The shape of the whole body does not say it, for one that sits or spreads its skirt is wider than high."""
    within = np.zeros_like(body)
    within[1:-1, 1:-1] = body[1:-1, 1:-1] & body[:-2, 1:-1] & body[2:, 1:-1] & body[1:-1, :-2] & body[1:-1, 2:]
    side = np.argwhere(body & ~within)[:, ::-1]
    away = np.hypot(*(side - middle).T)
    side = side[away <= max(2*half, away.min() + half)]
    spread, axes = np.linalg.eigh(np.cov(side.T)) if len(side) > 2 else (np.ones(2), None)
    if spread[1] <= 1.5*spread[0]:
        body_at = np.argwhere(body)[:, ::-1] - middle
        trunk = body_at[np.hypot(*body_at.T) <= away.min() + 3*half].mean(axis=0)
        return trunk / max(np.linalg.norm(trunk), 1e-6)
    trunk = [np.average(np.arange(body.shape[1-k]), weights=body.sum(axis=k)) - middle[k] for k in (0, 1)]
    return axes[:, 1] * (1 if axes[:, 1] @ trunk >= 0 else -1)


def shoulder_strip(limb, middle, half, body):
    """(strip, under): where `limb` (bool) lies along `body` (bool) on the shoulder's side beyond the round end. A turn away from the
    body opens light there, so this paint belongs to the body and leaves the limb. Beside it the body keeps as much paint `under` the
    limb as a turn by 15 degrees uncovers. The other side is the armpit, which opens and closes as the limb turns."""
    if not body.any():
        return np.zeros(limb.shape, bool), np.zeros(limb.shape, bool)
    down = down_the_side(middle, half, body)
    whole, win = limb, _round(limb, [middle], half/3)
    limb, body, middle = limb[win], body[win], [middle[0] - win[1].start, middle[1] - win[0].start]
    yy, xx = np.ogrid[:limb.shape[0], :limb.shape[1]]
    dx, dy = xx-middle[0], yy-middle[1]
    away = np.hypot(dx, dy)
    side = limb & (dx*down[0] + dy*down[1] < 0) & (away > half+1)
    out = np.zeros((2, *whole.shape), bool)
    strip = side & (away <= 1.5*half) & (ndimage.distance_transform_edt(~body) <= half/3) if body.any() else np.zeros_like(limb)
    if strip.any():
        opens = float(away[strip].max()) * math.sin(math.radians(15))
        under = side & ~strip & (away <= away[strip].max()) & (ndimage.distance_transform_edt(~strip) <= opens + 1)
        # What the cut parts from the limb would turn away with a hole beneath it. It goes with the strip.
        parts, _ = ndimage.label(limb & ~strip)
        apart = (parts > 0) & (parts != np.bincount(parts[parts > 0]).argmax()) if parts.any() else parts > 0
        beside = np.unique(parts[apart & ndimage.binary_dilation(strip)])
        strip = strip | np.isin(parts, beside[beside > 0])
        # A sliver that would stand out of the limb between the strip and the limb's own edge goes the same way.
        left = limb & ~strip
        wide = ndimage.distance_transform_edt(np.pad(left, 1))[1:-1, 1:-1] > max(2.0, half/8)
        thin, _ = ndimage.label(side & ~strip & (away <= away[strip].max()) & left & (ndimage.distance_transform_edt(~wide) > max(2.0, half/8) + 1))
        beside = np.unique(thin[ndimage.binary_dilation(strip)])
        strip = strip | np.isin(thin, beside[beside > 0])
        out[0][win], out[1][win] = strip, under & ~strip
    return out[0], out[1]


def whole_root(rgba, middle, body):
    """(limb, still piece, half): a short wide sleeve, as of a raised arm, keeps its corners. A round piece of its paint stays
    beneath and closes the turn. On the shoulder's side a strip along `body` goes from the limb to that piece, so that no light opens
    there. The armpit opens and closes as the limb turns, and paint left there would stand out as a corner."""
    win = _round(rgba[..., 3] >= 128, [middle], 1)
    half = max(2.0, float(_inside(rgba[win][..., 3] >= 128)[middle[1] - win[0].start, middle[0] - win[1].start]))
    yy, xx = np.ogrid[:rgba.shape[0], :rgba.shape[1]]
    away = np.hypot(xx-middle[0], yy-middle[1])
    strip, under = shoulder_strip(rgba[..., 3] > 0, middle, half, body)
    limb, piece = rgba.copy(), rgba.copy()
    limb[strip] = 0
    piece[(away > half+1) & ~strip & ~under] = 0
    return limb, piece, half


def kept_in_front(plate, behind, cover, parent, limb, source):
    """A copy of the set `behind` in which the layer `cover`, which lies in front of a limb, holds no paint where the picture shows that limb
    (`limb`, RGBA): what a model drew there lies behind the limb. It goes to `parent` beneath it. Where `cover` is itself that body, it goes
    to a piece of its own, `<cover>_under`, which all limbs of that body share. Where `source` shows the cover, the cover stays, also where the limb
    has the same colour: it lies in front. The body has no such claim, for a draft goes on with it beneath the whole limb. The set shows `plate` as before."""
    off = lambda paint: np.abs(paint[..., :3].astype(np.int16) - source[..., :3]).max(axis=2)
    at = (limb[..., 3] >= 128) & (behind.get(cover).alpha > 0)
    at &= (off(plate) > 24) | (cover == parent) & (off(limb) <= 24)
    if not at.any():
        return behind
    out = behind.copy()
    front = out.get(cover)
    if cover == parent:
        name = f"{cover}_under"
        if name in out.names():                 # another limb of this body has laid it there
            lower = out.get(name)
            both = at & (lower.alpha > 0) & (front.alpha < 255)
            share = front.rgba[both][:, 3:] / 255
            view = lower.rgba[both].astype(np.float32)
            view[:, :3] = view[:, :3]*(1 - share) + front.rgba[both][:, :3]*share
            view[:, 3] = 255*(share[:, 0] + view[:, 3]/255*(1 - share[:, 0]))
            lower.rgba[at] = front.rgba[at]
            lower.rgba[both] = np.rint(view)
            for part in (out.tree or {}).get("parts", ()):
                if part["name"] == name:
                    part["box"] = lower.bbox()
            front.rgba[at] = 0
            return out
        paint = np.zeros_like(front.rgba)
        paint[at] = front.rgba[at]
        order = out.ordered()
        lower = out.add(name, paint, id=out.next_id(), role=front.role)
        order.insert(order.index(front), lower)
        for z, layer in enumerate(order):
            layer.z = float(z)
        if out.tree is not None:
            out.tree["parts"].append(dict(name=name, id=lower.id, role="object", parent=parent, piece_of=parent, box=lower.bbox()))
    else:
        view = out.get(parent).rgba
        view[at] = np.where(plate[at][:, 3:] == 255, plate[at], front.rgba[at])
    front.rgba[at] = 0
    return out


def shoulder_off(lacks, joint, *line):
    """(px, `joint`): how wide the shoulder is that the picture shows and the draft lacks (`lacks`, bool), near where the limb is sewn on."""
    x, y = joint["middle"]
    yy, xx = np.ogrid[:lacks.shape[0], :lacks.shape[1]]
    near = lacks & (np.hypot(xx - x, yy - y) <= max(3*joint["radius"], 2*math.hypot(*line)))
    return (int(round(2*float(ndimage.distance_transform_edt(np.pad(near, 1)).max()))) if near.any() else 0), joint


def _flat(seen, held, line):
    """bool or None: whether the colours of `seen` (H, W, 3) within `held` (bool) lie flat, as in a drawing. None where that is too thin to tell."""
    from layer_matte import FLAT

    inner, square = ndimage.binary_erosion(held, iterations=2*line), np.ones((3, 3), np.uint8)
    return bool((cv2.absdiff(cv2.dilate(seen, square), cv2.erode(seen, square)).max(axis=2)[inner] <= 3).mean() >= FLAT) if inner.any() else None


def between_fingers(rgba, source, plate, figure, armhole):
    """The limb `rgba` of a flat drawing with the narrow strips that it closes in, as the lines between fingers, where `figure` (bool), the whole
    figure, says that they are no ground and `plate`, the picture without the limb, does not show them. In a photo they are shade upon the body. `armhole` stays as it is."""
    limb, line = rgba[..., 3] >= 128, max(3, round(max(rgba.shape[:2]) / 300))
    win = _round(limb, [], 4*line) if limb.any() else None
    if win is None or not _flat(np.ascontiguousarray(source[win][..., :3]), limb[win], max(2, round(max(limb.shape) / 500))):
        return rgba
    ball = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*line + 1,)*2)
    closed = cv2.morphologyEx(np.pad(limb[win], 2*line).astype(np.uint8), cv2.MORPH_CLOSE, ball)[2*line:-2*line, 2*line:-2*line] > 0
    apart = np.abs(source[win][..., :3].astype(np.int16) - plate[win][..., :3]).max(axis=2)
    strip = closed & ~limb[win] & figure[win] & ~armhole[win] & (source[win][..., 3] == 255) & (apart > 24)
    out = rgba.copy()
    out[win][strip] = source[win][strip]
    return out


def seam_beneath(rgba, source, plate, body, armhole, shown, firm=None):
    """An RGBA piece: the body's own paint, led on for a few pixels beneath the limb `rgba` where the two meet in `armhole` (bool). The edge of the
    limb is soft there, and what lies further behind would shine through as a line. Under the soft edge, and in the hairline that neither
    of the two holds though it is no ground, it is the picture itself, and the soft edge of `rgba` takes its colours. Where drawn body goes on beneath the limb, only that edge is led on.
    The picture itself lies there only within `shown` (bool): where the limb moves, its contour would stay behind.
    `firm` (bool) is where the body is solid. Its soft edge beneath the limb is half ground and is covered as well."""
    line = max(3, round(max(body.shape) / 300)) + 1
    limb = rgba[..., 3] > 0
    firm = body if firm is None else body & firm
    beside = firm & ~limb
    out = np.zeros_like(rgba)
    if not beside.any():
        return out
    gap, near = ndimage.distance_transform_edt(~beside, return_indices=True)
    opaque = source[..., 3] == 255
    thin = limb & armhole & (gap <= line) & opaque & (rgba[..., 3] < 255)
    under = limb & armhole & (gap <= line) & opaque & ~firm | thin & body
    out[under] = plate[tuple(near)][under]
    soft = thin & shown
    soft |= armhole & shown & ~limb & ~body & opaque & (gap <= 2) & (ndimage.distance_transform_edt(~limb) <= 2) & (
        np.abs(source[..., :3].astype(np.int16) - plate[..., :3]).max(axis=2) > 24)
    out[soft] = source[soft]
    out[under | soft, 3] = 255
    rgba[thin & shown, :3] = source[thin & shown][:, :3]        # it was taken off the ground, but here it lies on the body: over the picture it has to give the picture
    return out


def led_beneath(rgba, plate, body, line, beyond=None, *, turn=15):
    """An RGBA piece: the cloth of `body` (bool, as `plate` shows it), led on beneath the limb `rgba` past the start of its bend along `line`, so that no
    light opens in the corner between the two at a turn by up to `turn` degrees either way. It never stands out: at every angle between it lies
    beneath the limb or in that corner, which cloth rounds. Where the body ends in a drawn line, the piece ends in it as well."""
    out = np.zeros_like(rgba)
    start, end = (np.asarray(at, float) for at in line)
    long = float(np.linalg.norm(end - start))
    way = (end - start) / max(long, 1e-6)
    win = _round(rgba[..., 3] >= 128, [start, end], 2*long)
    y0, x0 = win[0].start, win[1].start
    part, body = rgba[win], body[win]
    limb = part[..., 3] >= 128
    h, w = limb.shape
    small = layerset.LayerSet(w, h)
    small.add("limb", part.copy(), id="L1", role="element")
    shift = lambda points: [[float(x) - x0, float(y) - y0] for x, y in points]
    motion = dict(kind="bend", range=[-40, 40], line=shift(line), **({"beyond": shift(beyond)} if beyond else {}))
    stack = layer_move.Stack(small, tree=dict(schema=layer_tree.SCHEMA, width=w, height=h, parts=[dict(
        name="limb", id="L1", role="object", parent=None, joint=dict(x=start[0] - x0, y=start[1] - y0, by="caller"), motion=motion)]))
    yy, xx = np.ogrid[:h, :w]
    past = (xx - start[0] + x0)*way[0] + (yy - start[1] + y0)*way[1]
    rests, shows = limb & (past <= 0), np.zeros_like(limb)
    round_ = max(3, round(long/8))
    stays, pad = (part[..., 3] == 255) & (past > 0) & ~body, 3*round_
    ball = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*round_ + 1,)*2)
    for angle in np.linspace(-turn, turn, 12):
        moved = _render_pose(stack, {"limb": float(angle)})[..., 3] >= 128
        shows |= ~moved
        whole = np.pad(moved | rests | body, pad, mode="edge").astype(np.uint8)
        stays &= moved | cv2.morphologyEx(whole, cv2.MORPH_CLOSE, ball)[pad:-pad, pad:-pad] > 0
    beside = body & ~limb
    if not (stays & shows).any() or not beside.any():
        return out
    # Only the corner where the limb is sewn on. Across an opening that the picture shows, or at an elbow that comes back to the body, nothing is led on.
    gap, near = ndimage.distance_transform_edt(~beside, return_indices=True)
    touch = beside & ndimage.binary_dilation(limb, iterations=2)
    ids, _ = ndimage.label(ndimage.binary_dilation(touch, iterations=2), np.ones((3, 3)))
    sewn = np.unique(ids[touch & (past <= 0) & (np.hypot(xx - start[0] + x0, yy - start[1] + y0) <= 2*long)])
    touch &= np.isin(ids, sewn[sewn > 0])
    stays &= (gap <= 2*round_) & touch[tuple(near)] & ndimage.binary_dilation(shows, iterations=2)
    stays = ndimage.binary_opening(np.pad(stays | body, pad, mode="edge"), iterations=1)[pad:-pad, pad:-pad] & stays      # no threads
    ids, _ = ndimage.label(stays, np.ones((3, 3)))
    good = np.unique(ids[stays & (gap <= 2) & (np.hypot(xx - end[0] + x0, yy - end[1] + y0) <= long)])     # at the end of the armhole, not further down
    stays &= np.isin(ids, good[good > 0])
    # The corner is where the two part in the picture. An arm that lies along the body further down has none here, and cloth cut off halfway shows its end.
    runs, _ = ndimage.label(ndimage.binary_dilation(touch, iterations=2), np.ones((3, 3)))
    whose = runs[tuple(near)]
    for run in np.unique(whose[stays]):
        own, seam = stays & (whose == run), touch & (runs == run)
        parts = np.argwhere(seam & (past >= past[seam].max() - 1))
        if np.hypot(*(np.argwhere(own)[:, None] - parts[None]).transpose(2, 0, 1)).min() > 2*round_:
            stays &= ~own
    if not (stays & shows).any():
        return out
    # Cloth goes on as it lies beside the edge, mirrored at it. The edge itself may be a drawn line, which is no cloth.
    paint = plate[win][..., :3]
    here = np.stack(np.broadcast_arrays(yy, xx))
    deep = np.rint(near + (near - here)).astype(int)
    deep = np.stack([np.clip(deep[0], 0, h - 1), np.clip(deep[1], 0, w - 1)])
    inside = beside[tuple(deep)]
    deep = np.where(inside, deep, near)
    view = out[win]
    view[stays, :3] = paint[tuple(deep)][stays]
    view[stays, 3] = 255
    return out


def seen_at_rest(moving, still, source, plate, body, joint, *, free, redrawn):
    """(limb, still piece): above the start of the bend nothing moves, so the picture itself stands there to the pixel, also in the narrow
    border around the limb, in the still piece. The soft edge of the limb there would only be laid over it. Beside the root the body may
    have come out narrower in what was taken from the draft (`redrawn`, bool). There the picture closes the shoulder too. All
    of it only in `free` (bool), where no other member lies."""
    (x, y), radius, way, start = joint["middle"], joint["radius"], joint["way"], joint["start"]
    yy, xx = np.ogrid[:body.shape[0], :body.shape[1]]
    limb = (moving[..., 3] > 0) | (still[..., 3] > 0)
    line = max(3, round(max(body.shape) / 300))
    near = ndimage.distance_transform_edt(~back_beside(limb, bend_line(limb, start, way))[0])      # a hand that comes back up here moves
    past = (xx - start[0])*way[0] + (yy - start[1])*way[1]
    # A little past the start the paint moves by a pixel or two, and where shoulder and limb meet that must open nothing.
    rests = (past <= 0) | (past <= radius/4) & (near <= 2) & ndimage.binary_dilation(body & ~limb, iterations=3)
    solid = free & (source[..., 3] == 255)
    exact = rests & (near <= line + 2) & solid & np.any(source[..., :3] != plate[..., :3], axis=2)
    exact |= redrawn & ~body & solid & (near <= radius) & ((xx - x)*way[0] + (yy - y)*way[1] <= radius)
    if (redrawn & solid & (near <= radius)).any():             # picture and draft meet at the shoulder where they agree best
        from gapfill import _cut

        reach = max(4, round(radius/2))
        ys, xs = np.nonzero(near <= 2*reach + 4)
        win = np.s_[max(0, ys.min()):ys.max() + 1, max(0, xs.min()):xs.max() + 1]
        stays = _cut(source[win][..., :3].astype(np.float32), plate[win][..., :3].astype(np.float32), (limb | exact)[win], 8*reach, False)
        exact[win] |= stays & (redrawn & solid & (past <= 0))[win]
    moving, still = moving.copy(), still.copy()
    still[exact] = source[exact]
    if (fades := exact & redrawn & body & ~limb).any():         # it ends softly upon the redrawn cloth
        inside = ndimage.distance_transform_edt(exact | limb | ~body)
        still[fades, 3] = np.rint(255*np.clip(inside[fades] / (line + 2), 0, 1))
    moving[exact & (moving[..., 3] < 255)] = 0
    return moving, still


def closed_to_body(piece, source, body, redrawn=None):
    """`piece`, shoulder paint that stays, solid where it borders on `body` (bool). There the soft edge of the limb lay on the body, and
    what the picture without the limb has beneath would shine through as a seam. It also takes what is
    `redrawn` (bool) in the narrow border of the body beside it."""
    solid = (source[..., 3] == 255)
    soft = (piece[..., 3] > 0) & (piece[..., 3] < 255) & solid & ndimage.binary_dilation(body, iterations=2)
    if redrawn is not None and (piece[..., 3] >= 128).any():
        border = ndimage.binary_dilation(piece[..., 3] >= 128, iterations=4) & ndimage.binary_dilation(body, iterations=2)
        soft |= border & solid & (piece[..., 3] < 255) & redrawn
    out = piece.copy()
    out[soft] = source[soft]
    return out


def levelled(source, plate, taken):
    """`plate` (H, W, 4) with its tone under `taken` (bool) led over from `source`, as far as the two show the same thing beside it in
    another tone. Each colour of the plate follows only what is of its own colour, so a dark bar does not tint the wall beside it."""
    from gapfill import DRIFT, _kept_near
    from layer_paint import window

    win = window(taken, .06)
    if win is None or min(taken.shape) < 48:
        return plate
    before, after, held = source[win][..., :3].astype(np.float32), plate[win][..., :3].astype(np.float32), taken[win]
    line = max(3, round(max(taken.shape) / 300))
    away = ndimage.distance_transform_edt(~held)
    off = ndimage.gaussian_filter(before, (1.5, 1.5, 0)) - ndimage.gaussian_filter(after, (1.5, 1.5, 0))
    most = np.abs(off).max(axis=2)
    # Where another thing lies close by, the smoothed colours are half its own.
    trust = (away > line + 4) & (source[win][..., 3] == 255) & (plate[win][..., 3] == 255) & (ndimage.maximum_filter(most, 7) <= 5*DRIFT)
    if not trust.any() or most[trust].max() < 1:
        return plate
    trust = trust * np.exp(-(most / (2.5*DRIFT)) ** 2)
    near = after[away <= 3*line]
    near = near[::max(1, len(near) // 4000)]
    centres = [near.mean(axis=0)]
    for _ in range(7):                                       # the colours that differ most, then the middle of what is like each
        far = np.min([((near - c) ** 2).sum(axis=1) for c in centres], axis=0)
        if far.max() < 200:
            break
        centres.append(near[far.argmax()])
    for _ in range(5):
        of = np.argmin([((near - c) ** 2).sum(axis=1) for c in centres], axis=0)
        centres = [near[of == k].mean(axis=0) if (of == k).any() else c for k, c in enumerate(centres)]
    lead, share = np.zeros_like(after), np.zeros(held.shape, np.float32)
    for c in centres:
        like = np.exp(-((after - c) ** 2).sum(axis=2) / 400).astype(np.float32)
        said = (trust * like).astype(np.float32)
        if said.sum() >= 20:
            lead += like[..., None] * _kept_near(off, said, 4, "nearest")
        share += like
    lead *= (np.clip(share / .05, 0, 1) / np.maximum(share, 1e-3))[..., None]
    out = plate.copy()
    out[win][..., :3] = np.clip(np.rint(after + lead), 0, 255)
    return out


def with_line(rgba, source, plate, body, free):
    """The limb `rgba` with the whole drawn line around it. A cutout often ends in the middle of the line, and the outer half would stay
    behind when the limb turns. In a drawing, what lies beside the limb darker than `plate`, the picture without it, is its line: opaque
    as far as `plate` makes it necessary, as in the lift off a known ground. On `body` (bool) only a line that `layer_matte.own_line`
    finds counts, since folds lie there too. A photo keeps its edge. Only in `free` (bool)."""
    from layer_matte import own_line
    from layer_paint import window

    whole = rgba[..., 3] >= 128
    if (win := window(whole, .04)) is None:
        return rgba
    line = max(2, round(max(whole.shape) / 500))
    held, seen, bare, on, free = whole[win], np.ascontiguousarray(source[win][..., :3]), plate[win][..., :3], body[win], free[win]
    if (flat := _flat(seen, held, line)) is None:
        return rgba
    step = seen.astype(np.int16) - bare
    apart, most, near = np.abs(step).max(axis=2), step.max(axis=2), ndimage.distance_transform_edt(~held)
    ring = (near > line + 3) & (near <= 4*line + 3) & ~on
    noise = min(12, max(2, float(np.percentile(apart[ring], 75)))) if ring.any() else 2     # a patterned ground that was drawn anew differs all over
    gray = cv2.cvtColor(seen, cv2.COLOR_RGB2GRAY)
    narrow = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((2*line + 3,)*2, np.uint8))
    if (free & (near > 0) & (near <= line + 1) & ~on & (narrow > 12)).sum() < .5*((near > 0) & (near <= line + 1) & ~on).sum():      # a bold line
        narrow = np.maximum(narrow, cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((6*line + 3,)*2, np.uint8)))
    darker = free & (most <= 2*noise)
    drawn = darker & ~held & (near <= line + 1) & (ndimage.maximum_filter(narrow, 3) > 12) & (apart > max(3*noise, 8))
    if on.any():
        drawn &= ~on | own_line(seen, held) if flat else ~on
    ids, count = ndimage.label(drawn, np.ones((3, 3)))
    drawn = np.isin(ids, 1 + np.flatnonzero(np.bincount(ids.ravel(), minlength=count + 1)[1:] >= 4*line))
    if not drawn.any():
        return rgba
    # Hatching and patterns are not flat. There it is the line itself that tells a drawing, for it runs along most of the outline.
    outline = (near > 0) & (near <= 1) & ~on
    if not flat and (not outline.any() or ndimage.binary_dilation(drawn, iterations=line + 1)[outline].mean() < .5):
        return rgba
    # A bold line is wider than that. It goes on as far as its colour does.
    ink = np.median(seen[drawn].astype(np.float32), axis=0)
    like = np.abs(seen - ink).max(axis=2) <= 40
    wide = line + 1
    while wide < 5*line and like[(near > wide) & (near <= wide + 1) & ~on].mean() >= .5:
        wide += 1
    bold = darker & ~held & ~on & (near <= wide) & (apart > max(3*noise, 24)) & like
    drawn |= ndimage.binary_propagation(drawn & bold, mask=bold)
    out = rgba.copy()
    paint = out[win]
    closed = cv2.morphologyEx(np.pad(held | drawn, 3).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((2*line - 1,)*2, np.uint8))[3:-3, 3:-3] > 0
    between = closed & ~held & ~drawn & ndimage.binary_dilation(drawn, iterations=line) & ~on & free & ((apart > 24) | (paint[..., 3] > 0))
    rim = ndimage.binary_dilation(drawn) & ~(held | drawn | between | on) & darker & (apart > 2*noise)
    colour, behind = seen.astype(np.float32), bare.astype(np.float32)
    least = np.ceil(255*np.clip(((behind - colour) / np.maximum(behind, 1)).max(axis=2), 0, 1)) / 255
    inside = ndimage.distance_transform_edt(held | drawn | between) > 1
    share = np.where(rim | drawn & ~(inside & (least > .5)), least, 1)
    edit = drawn | between | rim | held & (paint[..., 3] < 255) & ndimage.binary_dilation(drawn | between, iterations=2)
    part = share[edit][:, None]
    paint[edit, :3] = np.clip(np.rint((colour[edit] - behind[edit]*(1 - part)) / np.maximum(part, 1/255)), 0, 255)
    paint[edit, 3] = np.rint(255*share[edit])
    paint[paint[..., 3] == 0] = 0
    return out


def shade_on_body(source, plate, limbs, body, where):
    """[bool (H, W)]: places of the body beside `limbs` (bool) where the picture shows the rim and the shade that the limb leaves on it, and `plate`, the
    picture without the limb, shows the same body without them. Each reaches from the limb to where the two agree, so that a join there does not show.
    `body` (bool) is where both show it. Only within `where` (bool)."""
    from gapfill import ZONE, _cut
    from layer_paint import window

    side = max(limbs.shape)
    line, reach = max(3, round(side / 300)), max(8, round(side * .04))
    win = window(limbs, .06)
    if win is None or not (body & where).any():
        return []
    held, on = limbs[win], (body & where)[win]
    seen, bare = source[win][..., :3].astype(np.float32), plate[win][..., :3].astype(np.float32)
    bare = np.where(on[..., None], bare, seen)
    core = held | on & (ndimage.distance_transform_edt(~held) <= line)       # the rim itself always goes
    # Where it makes no difference to the eye, the join runs near the limb: what the picture shows further off is the picture's.
    apart = np.abs(seen - bare).max(axis=2) + .2*ndimage.distance_transform_edt(~held)
    shape = _cut(np.zeros_like(seen), np.repeat(apart[..., None], 3, axis=2), core, reach / ZONE, False) & on & ~held
    off = np.abs(ndimage.gaussian_filter(seen, (1, 1, 0)) - ndimage.gaussian_filter(bare, (1, 1, 0))).max(axis=2)
    ids, count = ndimage.label(shape, np.ones((3, 3)))
    out = []
    for number in range(1, count + 1):
        place = ids == number
        if (place & (off > 24)).sum() >= line**2:
            out.append(np.zeros_like(limbs))
            out[-1][win] = place
    return out


def lines_cut(source, plate, place, limbs, body):
    """bool (H, W): where a line, a seam or a pattern that `source` shows in or at `place` (bool, from `shade_on_body`) does not go on in `plate`, the
    picture without `limbs` (bool) as `joined_softly` gives it: at the join upon `body` (bool) the two differ along it, or within the place `plate` has none near.
    It rather marks one too many."""
    import cv2
    from layer_paint import window

    out = np.zeros_like(place)
    win = window(place, .06) if place.any() else None
    if win is None:
        return out
    line, square = max(3, round(max(place.shape) / 300)), np.ones((3, 3), bool)
    seen, bare, inside = (np.ascontiguousarray(a) for a in (source[win][..., :3], plate[win][..., :3], place[win]))
    free = ndimage.distance_transform_edt(~limbs[win]) > line        # the limb's own rim is no line of the clothes

    def runs(mask, least):
        ids, count = ndimage.label(mask, square)
        return mask & (np.bincount(ids.ravel(), minlength=count + 1) >= least)[ids]

    def edges(image, strong):
        soft = cv2.GaussianBlur(image, (0, 0), 1.2)
        return np.logical_or.reduce([cv2.Canny(np.ascontiguousarray(soft[..., k]), strong / 2, strong) > 0 for k in range(3)])

    off = np.abs(seen.astype(np.int16) - bare).max(axis=2)
    drawn = np.max([(ndimage.maximum_filter(a, (3, 3, 1)).astype(np.int16) - ndimage.minimum_filter(a, (3, 3, 1))).max(axis=2) for a in (seen, bare)], axis=0)
    join = inside & free & ndimage.binary_dilation(body[win] & ~limbs[win] & ~inside, square)
    # Faint paint has to differ for longer than a line is wide, a hard line that is cut across only for a part of its width.
    cut = runs(join & (off > 24) & (drawn > 40), 1.5*line) | runs(join & (off > 48) & (drawn > 96), max(2, line / 2))
    gone = inside & free & edges(seen, 90) & (ndimage.distance_transform_edt(~edges(bare, 45)) > .75*line)
    out[win] = cut | runs(gone, 2*line)
    return out


def joined_softly(source, plate, places, limbs, body):
    """`plate` (H, W, 4) with the step of tone at the outer edge of `places` (bool, from `shade_on_body`) led on into it and beneath `limbs` (bool), fading out, so that the join
    upon `body` (bool) is no line. The rim and the shade of the limb lie within the places and have no say."""
    from layer_paint import window

    win = window(places, .06) if places.any() else None
    if win is None:
        return plate
    line, reach = max(3, round(max(body.shape) / 300)), max(8, round(max(body.shape) * .04))
    held, on = (places | limbs)[win], body[win]
    near, at = ndimage.distance_transform_edt(~held, return_indices=True)
    ring = (ndimage.binary_erosion(on | held, iterations=line) & ~held & (near <= 2*line) & places[win][tuple(at)] & (ndimage.distance_transform_edt(~limbs[win]) > line)).astype(np.float32)
    off = source[win][..., :3].astype(np.float32) - plate[win][..., :3]
    weight = ndimage.gaussian_filter(ring, 2*line)
    smooth = np.stack([ndimage.gaussian_filter(off[..., k]*ring, 2*line) for k in range(3)], axis=2) / np.maximum(weight, 1e-4)[..., None]
    if not (weight > .02).any():
        return plate
    far, at = ndimage.distance_transform_edt(weight <= .02, return_indices=True)
    smooth = ndimage.gaussian_filter(smooth[tuple(at)], (line, line, 0))
    deep = ndimage.distance_transform_edt(ring == 0)
    fade = np.exp(-(deep / (reach/2))**2)[..., None] * (held & on)[..., None]
    out = plate.copy()
    out[win][..., :3] = np.clip(np.rint(plate[win][..., :3] + smooth*fade), 0, 255)
    return out


def paint_behind(plate, behind, wanted, where):
    """(plate, set behind) with the colours of `wanted` in `where` (bool). Every layer that shows there takes the same step, so soft edges
    stay soft. What an exact correction or another blend covers is left."""
    out = behind.copy()
    where = where & (plate[..., 3] == 255) & np.any(wanted[..., :3] != plate[..., :3], axis=2)
    layers = [la for la in out.ordered() if la.visible]
    plain = [la for la in layers if la.blend == "normal" and la.opacity == 1 and not out.rest_patch_carrier(la)]
    for la in layers:
        if la not in plain:
            where &= la.alpha == 0
    if not where.any():
        return plate, behind
    step = wanted[where][:, :3].astype(np.int16) - plate[where][:, :3]
    for la in plain:
        view = la.rgba
        seen = view[where]
        seen[..., :3] = np.where(seen[:, 3:] > 0, np.clip(seen[:, :3] + step, 0, 255), seen[:, :3])
        view[where] = seen
    truth = plate.copy()
    truth[where] = out.composite()[where]
    return truth, out


def cut_to_agreement(source, plate, box, held, soft=None):
    """(shape, share): of the bool `box` in which `plate` counts, the part up to where it shows most nearly the same as `source`, and how
    much of the plate stands at each pixel. Where the two agree nowhere, it fades over a narrow stretch instead of ending as a line."""
    from gapfill import _cut

    band = soft or max(6, round(max(box.shape) / 60))
    depth = ndimage.distance_transform_edt(np.pad(box | held, 1, mode="edge"))[1:-1, 1:-1]
    core = (depth > band) & box | held
    shape = (_cut(source[..., :3].astype(np.float32), plate[..., :3].astype(np.float32), core, 8*band, False) | core) & (box | held)
    inside = ndimage.distance_transform_edt(np.pad(shape, 1, mode="edge"))[1:-1, 1:-1]
    fade = max(3, band // 2)
    return shape & ~held, np.where(held, 1, np.clip(inside / fade, 0, 1)) * shape


def drawn_apart(source, plate, taken, free):
    """[bool (H, W)]: places beside `taken`, within `free`, where picture and plate show the same thing drawn differently, so that a join
    at the outline of `taken` would run through it. Each reaches to where the two agree."""
    from layer_paint import seam_ground

    mine = ndimage.binary_dilation(taken, np.ones((3, 3)))
    run = seam_ground(source, plate, mine, free & ~mine)
    least = (.02 * max(taken.shape)) ** 2
    broad = ndimage.binary_opening(run, np.ones((3, 3)), iterations=2)
    places, count = ndimage.label(ndimage.binary_propagation(broad, mask=run), np.ones((3, 3)))
    out = []
    for number in range(1, count + 1):
        place = places == number
        if place.sum() >= least:
            # the narrow border along the limb goes with it
            out.append(place | ndimage.binary_dilation(place, np.ones((3, 3)), iterations=3) & mine & free)
    return out


def _left_out(spots, unlike):
    """The pieces of `spots` (bool) that are for the most part `unlike` (bool) the ground."""
    ids, count = ndimage.label(spots)
    return np.isin(ids, 1 + np.flatnonzero(ndimage.mean(unlike, ids, np.arange(1, count + 1)) > .5)) if count else spots


def all_true_behind(source, plate, behind, members, taken, armhole=None, figure=None):
    """`true_behind` for every body that a member of `members` turns on, and then for what lies over such a joint (`root_under`), as a strap, a collar or
    a held thing. The body stays with the parent: what lies over it only takes and gives paint of its own. (plate, set behind, {name: report})"""
    turning = [m for m in members if m.get("round_root") or m.get("root_under")]
    bodies = [name for name in dict.fromkeys(m.get("parent") for m in turning) if name in behind.names()]
    things = [name for name in dict.fromkeys(m.get("root_under") for m in turning) if name in behind.names() and name not in bodies]
    trued = {}
    for name in bodies:
        plate, behind, trued[name] = true_behind(source, plate, behind, name, taken, armhole, figure, things=things)
    for name in things:
        plate, behind, trued[name] = true_behind(source, plate, behind, name, taken, over=True)
    return plate, behind, trued


def outline_notes(source, plate, figure, body, limbs, drawn):
    """What a caller should know of `figure` (bool), the whole figure as it was cut out: [{what, at, px}], and a map (0, 1, 2) of those places. `body` and `drawn` (bool)
    are the body now and as the draft shows it, `limbs` (bool) the members. "left out" is closed in by the outline, but no part of it, and the picture
    shows there something else than the draft, in colours of the figure and not of the ground. "apart" touches neither body nor limb. "added" is body only by the word of the outline: the draft has ground there."""
    from layer_matte import GAP, _own_colours

    side = max(figure.shape)
    least, line = max(9, (side*.015)**2), max(1, round(side/300))
    apart = np.abs(source[..., :3].astype(np.int16) - plate[..., :3]).max(axis=2) > 8
    whole = figure | limbs
    out, shown = [], np.zeros(figure.shape, np.uint8)
    ids, _ = ndimage.label(whole, np.ones((3, 3)))
    ours = np.isin(ids, np.unique(ids[whole & (body | limbs)]))
    added = ndimage.binary_opening(figure & body & ~drawn & ~limbs, np.ones((3, 3)), iterations=line)
    holes = ndimage.binary_fill_holes(whole) & ~whole
    own, ground = figure & ~limbs, ~whole & ~holes
    if (holes & apart).any() and own.sum() >= GAP[2] and ground.sum() >= GAP[2]:
        # An opening beside the arm shows the ground, and the draft may have changed it. That is no fault of the outline.
        to_own, to_ground = (_own_colours(source[..., :3], seen, max(8, round(side*.15)))(source[..., :3], holes) for seen in (own, ground))
        ids, count = ndimage.label(holes)
        like = ndimage.sum_labels(apart & (to_own + GAP[0] < to_ground), ids, np.arange(1, count + 1)) / np.maximum(1, ndimage.sum_labels(apart, ids, np.arange(1, count + 1)))
        holes = np.isin(ids, 1 + np.flatnonzero(like > .5))
    for what, places, counts, tint in (("left out", holes, apart, 1), ("apart", whole & ~ours, whole, 2), ("added", added, added, 2)):
        ids, count = ndimage.label(places)
        size = ndimage.sum_labels(places & counts, ids, np.arange(1, count + 1)) if count else []
        at = ndimage.find_objects(ids)
        for k in np.argsort(-np.asarray(size), kind="stable"):
            if size[k] >= least:
                ys, xs = at[k]
                out.append(dict(what=what, at=[xs.start, ys.start, xs.stop, ys.stop], px=int((ids[at[k]] == k + 1).sum())))
                shown[at[k]][ids[at[k]] == k + 1] = tint
    return out, shown


def still_drawn(source, plate, limb, ground):
    """bool (H, W): the rim of `limb` (bool) beside the `ground` (bool) that `plate`, the picture without the limb, still shows as `source` does: an empty sleeve,
    a stump or a hand is left there. Empty where such a stretch is no longer than 6 % of the picture, as at the shoulder, which stays."""
    h, w = limb.shape
    line = max(3, round(max(h, w) / 300))
    out = np.zeros_like(limb)
    deep, at = ndimage.distance_transform_edt(~ground, return_indices=True)
    y, x = np.nonzero(limb & (deep >= 2*line) & (deep <= 3*line))
    if not ground.any() or not len(y):
        return out
    gy, gx = at[:, y, x]
    past = 2*line / deep[y, x]
    oy, ox = np.rint(gy + (gy - y)*past).astype(int), np.rint(gx + (gx - x)*past).astype(int)
    inside = (oy >= 0) & (ox >= 0) & (oy < h) & (ox < w)
    y, x, oy, ox = (v[inside] for v in (y, x, oy, ox))
    seen, bare = (ndimage.gaussian_filter(rgb[..., :3].astype(np.float32), (1.5, 1.5, 0)) for rgb in (source, plate))

    def off(one, two):
        return np.abs(one - two).max(axis=1)

    step = off(seen[y, x], seen[oy, ox])
    same = ground[oy, ox] & (step > 30) & (off(seen[y, x], bare[y, x]) < .35*step) & (off(bare[y, x], bare[oy, ox]) > .6*step)
    out[y[same], x[same]] = True
    ids, count = ndimage.label(ndimage.binary_closing(out, iterations=line), np.ones((3, 3)))
    size = np.bincount(ids.ravel(), minlength=count + 1)
    return (size > .06*max(h, w)*line)[ids] & (ids > 0)


def seen_on_ground(source, plate, body, limbs, ground):
    """[{at, px}]: where the picture shows something else than the draft and no part holds it, so that it lies on the `ground` (bool). `body` and `limbs` are bool."""
    side = max(ground.shape)
    differs = np.abs(source[..., :3].astype(np.int16) - plate[..., :3]).max(axis=2) > 8
    border = ndimage.binary_dilation(limbs, iterations=max(3, round(side/300)))
    ids, count = ndimage.label(ndimage.binary_opening(differs & ground & ~body & ~border, np.ones((3, 3))))
    size, at = np.bincount(ids.ravel(), minlength=count + 1)[1:], ndimage.find_objects(ids)
    return [dict(at=[at[k][1].start, at[k][0].start, at[k][1].stop, at[k][0].stop], px=int(size[k]))
            for k in np.argsort(-size, kind="stable") if size[k] >= max(9, (side*.015)**2)]


def true_behind(source, plate, behind, cover, taken, armhole=None, figure=None, over=False, things=()):
    """(plate, set behind, report): what `source` shows beside the limbs is the truth, for the body `cover` as for the ground. The
    picture without them counts only where they lay (`taken`). Where the redrawn body came back wider, it ends where `source`
    shows its side and the ground goes on. Where it came back narrower, its own paint stays on it.

    In a narrow border along the limbs the paint is mixed with their contour. What shows the body or the ground clearly goes there,
    the rest follows the side it lies on and takes that side's nearest paint. In `armhole` (bool), where the limb is sewn on, the seam between
    the two is the body's own and stays as the picture shows it. `figure` (bool), the whole figure cut out of `source`, decides instead of
    the colours what the picture shows of the body. In that border it decides only what lies past its outline, which is ground.
    `over`: `cover` is no body but a thing that lies over it. It takes only what clearly has its own colours, and gives up what clearly has others.
    `things`: the names of such layers. The body takes nothing from them.
    Without `figure` the colours alone decide. What needs a sure outline, as a closed in spot, a pale spot or a soft edge, is then left as it was."""
    from layer_matte import GAP, _own_colours
    from layer_paint import window

    side, shape = max(taken.shape), taken.shape
    none = dict(body_px=0, ground_px=0, wider_px=0, narrower_px=0)
    apart = np.abs(source[..., :3].astype(np.int16) - plate[..., :3]).max(axis=2)
    free = ~taken & (source[..., 3] == 255) & (plate[..., 3] == 255)
    differs = GAP[1] if figure is None else GAP[0]             # with the outline known, pale cloth on pale ground can be told apart too
    if not (free & (apart > differs)).any():
        return plate, behind, none
    out = behind.copy()
    owners = [la for la in out.ordered() if la.visible and la.blend == "normal" and la.opacity == 1 and not out.rest_patch_carrier(la)]
    top = np.full(shape, -1)
    for k, la in enumerate(owners):
        top[la.alpha >= 128] = k
    own = [la.name for la in owners].index(cover)
    free &= ~np.isin(top, [k for k, la in enumerate(owners) if la.name in things])
    bare_ground = np.isin(top, [-1, *(k for k, la in enumerate(owners) if la.role == "background")])
    # Another blend over a pixel, as a shadow, would tint what is written there.
    for la in out.layers:
        if la.visible and la not in owners:
            free &= la.alpha == 0
    line = max(3, round(side/300))
    win = window(free & (apart > differs) | taken, .06)
    a, off, open_, held, lies = source[win][..., :3], apart[win], free[win], taken[win], top[win] == own
    clear = open_ & (off > GAP[1])
    reach = max(8, round(side*.05))
    # Either side is learned where both pictures show it, and the body also on the limb just beside it.
    body_seen = lies & ~held & (off <= GAP[1]) | (not over) & held & ndimage.binary_dilation(lies, iterations=max(2, round(side*.012)))
    ground_seen = ~lies & ~held & (off <= GAP[1])
    # A finder leaves spots of the body out. One closed in by it is the ground only where it looks like the ground around the figure.
    spots = ndimage.binary_fill_holes(lies | held) & ~lies & ~held & bare_ground[win]     # another part is no spot
    if figure is not None and not over and spots.any() and (ground_seen & ~spots).sum() >= GAP[2]:
        ground_seen &= ~spots
        spots = _left_out(spots, _own_colours(a, ground_seen, max(reach, round(side*.15)))(a, spots) > 2*GAP[1])
        lies = lies | spots
    else:
        spots[:] = False
    if body_seen.sum() < GAP[2] or ground_seen.sum() < GAP[2]:
        return plate, behind, none
    to_body, to_ground = (_own_colours(a, seen, reach)(a, clear) for seen in (body_seen, ground_seen))
    border = ndimage.distance_transform_edt(~held) <= line
    says_body = clear & (to_body <= GAP[1]) & (to_body + GAP[0] < to_ground)
    says_ground = clear & (to_ground + GAP[0] < to_body) & ((to_ground <= 2*GAP[1]) | (figure is None))
    # One pixel of a like colour says nothing. A side is a place that holds together, and it joins what is known of that side.
    few = max(1, round(side/1024))
    body_core = ndimage.binary_opening(says_body, np.ones((3, 3)), iterations=few)
    ground_core = ndimage.binary_opening(says_ground, np.ones((3, 3)), iterations=few)
    ring = max(2, line)
    body_core = ndimage.binary_propagation(body_core & ndimage.binary_dilation(lies, iterations=ring), mask=body_core)
    ground_core = ndimage.binary_propagation(ground_core & ndimage.binary_dilation(~lies | held, iterations=ring), mask=ground_core)
    known = open_ & ~clear & ~border | body_core | ground_core
    is_body = np.where(body_core, True, np.where(ground_core, False, lies))
    # The rest, as a contour or a texture, goes with the nearest place that is known, and a contour goes with the body.
    if not known.any():
        return plate, behind, none
    gap, near = ndimage.distance_transform_edt(~known, return_indices=True)
    body_gap = ndimage.distance_transform_edt(~body_core) if body_core.any() else np.full(gap.shape, np.inf)
    rest = open_ & ~known
    is_body = np.where(rest, np.where(gap <= 4*line, is_body[tuple(near)], lies) | (body_gap <= line), is_body)
    # A pale spot within the body is no ground that shows through.
    if figure is not None:
        is_body |= lies & ~held & (to_ground > GAP[1]) & ndimage.binary_fill_holes(is_body | held)
    told, beyond, shown = np.zeros_like(lies), np.zeros_like(lies), np.ones_like(lies) if figure is None else figure[win]
    if figure is not None:
        ground = bare_ground[win]
        inner = lies & ~held & shown
        # Beside a limb the outline of the figure is that of the limb. Only what hangs together with the body away from it is the body.
        grown = ndimage.binary_propagation(inner, mask=inner | shown & ground & open_ & ~border)
        told = open_ & (grown | ~border & ~shown & lies & (off > differs) | ~border & ground & ~grown)
        beyond = open_ & border & ~shown        # past the outline of the whole figure lies the ground, close beside a limb too
        told |= beyond
        is_body = np.where(told, grown & ~beyond, is_body)
    if over:
        is_body = np.where(body_core, True, np.where(ground_core, False, lies))
    change = (is_body != lies) | spots & is_body
    # The colours of the body were learned on the limb as well, so in the border they may be the contour of a hand.
    sure = open_ & (~border | body_core & is_body & (figure is None) | ground_core & ~is_body)
    if beyond.any():
        sure |= beyond & change & ~ndimage.binary_dilation(shown)      # ground that was ground already keeps its paint: here the limb has a halo
    if armhole is not None:
        bare = ~is_body & ~held                 # a dark line is like the dark in the ground, but between body and limb there is no ground
        sure |= open_ & armhole[win] & is_body & ((to_body <= to_ground) | (ndimage.distance_transform_edt(~bare) > 2*line if bare.any() else True))
    write = open_ & (clear | change)
    paint = plate[win].copy()
    paint[sure & open_] = source[win][sure & open_]
    borrow = write & ~sure                      # its own paint is the limb's contour, which leaves with the limb
    if borrow.any():
        good = open_ & (sure | ~clear)
        for one in (is_body, ~is_body):
            if (good & one).any() and (borrow & one).any():
                at = ndimage.distance_transform_edt(~(good & one), return_distances=False, return_indices=True)
                paint[borrow & one] = paint[tuple(at)][borrow & one]
    write |= sure & (off > 0)
    # Cloth that the draft lacks ends upon the ground in pixels that are half ground. They take the colour of the cloth beside them.
    edge = change & is_body & write & ndimage.binary_dilation(~is_body & ~held)
    inner = is_body & ~held & sure & ~ndimage.binary_dilation(~is_body & ~held, iterations=2)
    share = np.ones(edge.shape, np.float32)
    if figure is not None and edge.any() and inner.any():
        far, at = ndimage.distance_transform_edt(~inner, return_indices=True)
        edge &= far <= 4
        cloth, ground = paint[tuple(at)][..., :3].astype(np.float32), plate[win][..., :3].astype(np.float32)
        step = cloth - ground
        share[edge] = np.clip(((a - ground)*step).sum(axis=2) / np.maximum((step**2).sum(axis=2), 1), 0, 1)[edge]
        paint[edge] = paint[tuple(at)][edge]
    else:
        edge[:] = False
    owner = top[win].copy()
    if (change & ~is_body).any():               # the ground that is seen beside it goes on there
        bare = ~lies & (owner >= 0)
        at = ndimage.distance_transform_edt(~bare, return_distances=False, return_indices=True)
        owner[change & ~is_body] = owner[tuple(at)][change & ~is_body]
    owner[change & is_body] = own
    write &= owner >= 0
    for k, la in enumerate(owners):
        view = la.rgba[win]
        view[write & (owner < k)] = 0
        view[write & (owner == k)] = paint[write & (owner == k)]
    truth = plate.copy()
    truth[win][write] = paint[write]
    if edge.any():
        view = out.get(cover).rgba[win]
        view[edge, 3] = np.rint(255*share[edge])
        shown = out.composite()[win]
        if (bare := edge & (shown[..., 3] < 255)).any():        # nothing lies behind it there
            view[bare, 3] = 255
            shown = out.composite()[win]
        truth[win][edge] = shown[edge]

    def width(mask):
        return int(round(2 * ndimage.distance_transform_edt(np.pad(mask, 1)).max())) if mask.any() else 0

    gained, lost = write & change & is_body, write & change & ~is_body
    return truth, out, dict(body_px=int(gained.sum()), ground_px=int(lost.sum()), wider_px=width(lost), narrower_px=width(gained))


def standing_root(rgba, rounded, pivot, half, *, source=None, plate=None, taken=None):
    """The paint a rounded root cuts off, as a still piece for the body, or None. It runs on under the round end, so a turn opens no gap.
    With `source` and `plate`, the narrow paint between it and the body that left with the limb and is in no member (`taken`) stays too."""
    reach = max(4, round(max(rgba.shape) / 150))
    whole, win = rgba, _round(rgba[..., 3] > 0, [pivot], max(half + 1, reach + 2) + 2)
    rgba, rounded, pivot = rgba[win], rounded[win], [pivot[0] - win[1].start, pivot[1] - win[0].start]
    lost = rgba[..., 3].astype(np.int16) > rounded[..., 3]
    if not ndimage.binary_opening(lost, iterations=1).any():
        return None
    yy, xx = np.ogrid[:lost.shape[0], :lost.shape[1]]
    under = np.hypot(xx-pivot[0], yy-pivot[1]) <= half+1
    under &= ndimage.distance_transform_edt(~lost) <= half
    # Only what was cut off as a whole stands. The thin rim that the round end shaved off is no paint of the body.
    groups, _ = ndimage.label(lost | under, np.ones((3, 3)))
    kept = np.unique(groups[ndimage.binary_opening(lost, iterations=1)])
    lost &= np.isin(groups, kept[kept > 0])
    under &= np.isin(groups, kept[kept > 0])
    piece = rgba.copy()
    piece[~(lost | under)] = 0
    if source is not None:      # the outline ends a hair before the body, and the empty picture would shine through there
        source, plate, taken = source[win], plate[win], taken[win]
        gone = np.abs(source[..., :3].astype(np.int16) - plate[..., :3]).max(axis=2) > 24
        gone &= (source[..., 3] == 255) & ~(taken & ~lost)
        near, broad = ndimage.distance_transform_edt(~lost) <= reach, ndimage.binary_opening(lost, iterations=2)
        near &= ndimage.distance_transform_edt(~broad) <= reach + 2 if broad.any() else False
        seam = ndimage.binary_propagation(ndimage.binary_dilation(lost, np.ones((3, 3))) & gone & near, mask=gone & near)
        piece[seam] = source[seam]
    out = np.zeros_like(whole)
    out[win] = piece
    return out


def divide_front_arm(rgba, shoulder, elbow, *, forearm=None):
    """Split a common sleeve raster at the elbow and keep paint under the cut."""
    axis = np.asarray(elbow, dtype=float) - shoulder
    axis /= np.linalg.norm(axis)
    yy, xx = np.ogrid[:rgba.shape[0], :rgba.shape[1]]
    ex, ey = elbow
    lower = ((xx-ex)*axis[0] + (yy-ey)*axis[1] >= 0) if forearm is None else forearm
    upper_rgba, lower_rgba = rgba.copy(), rgba.copy()
    upper_rgba[lower] = 0
    lower_rgba[~lower] = 0
    if not upper_rgba[..., 3].any() or not lower_rgba[..., 3].any():
        raise ValueError("The elbow must divide visible upper and lower arm paint.")
    # The upper arm carries an overlap of its own source paint beneath the
    # forearm. The same rounded-root fitter closes the moving forearm end.
    _, half = _limb_axis_and_width(lower_rgba[..., 3] >= 128, elbow, 32)
    overlap = lower & ((xx-ex)**2 + (yy-ey)**2 <= half**2)
    upper_rgba[overlap] = rgba[overlap]
    cap, _ = round_front_root(lower_rgba, elbow, upper_rgba[..., 3] >= 128)
    extend = cap[..., 3] > lower_rgba[..., 3]
    lower_rgba[extend] = cap[extend]
    return upper_rgba, lower_rgba

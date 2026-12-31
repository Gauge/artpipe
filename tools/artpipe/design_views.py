"""Multi-view character turnarounds, callout sheets, part edits and consistency reports."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
from pathlib import Path

import model_profiles as profiles
import pose_lib

SCHEMA = "artpipe.views.v1"
VIEW_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
RESERVED_VIEW_NAMES = frozenset({
    "sheet", "control", "views", "frames", "base", "set",
    "changes", "outside-diff", "consistency", "source", "mask",
})
CANONICAL_ANGLE_NAMES = {
    0: "front",
    45: "three_quarter",
    90: "side",
    135: "back_three_quarter",
    180: "back",
    225: "left_back_three_quarter",
    270: "left_side",
    315: "left_three_quarter",
}
DEFAULT_THRESHOLDS = {
    "min_similarity": 0.62,
    "min_back_similarity": 0.52,
    "min_callout_similarity": 0.28,
    "min_face_similarity": 0.58,
    "max_height_drift": 0.08,
    "max_raw_height_drift": None,
    "max_palette_drift": 0.125,
    "max_appendage_drift": 0.30,
    "device": "auto",
}
VIEW_KEYS = frozenset({
    "name", "yaw", "pitch", "prompt", "pose", "keypoints",
    "figure_scale", "size", "normalize", "seed",
    "mask", "box", "element", "feather", "context",
})
RECOLOR_KEYS = frozenset({
    "name", "color", "palette", "source_color", "tolerance",
    "bounds", "mask", "masks", "views", "preserve_luminance",
})


def _is_num(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def angle_name(angle: float, index: int, seen: set[str]) -> str:
    norm = float(angle) % 360.0
    rounded = round(norm)
    if abs(norm - rounded) < 1e-3 and int(rounded) % 360 in CANONICAL_ANGLE_NAMES:
        candidate = CANONICAL_ANGLE_NAMES[int(rounded) % 360]
    elif abs(norm - rounded) < 1e-3:
        candidate = f"deg_{int(rounded) % 360:03d}"
    else:
        candidate = f"view_{index:02d}"
    if candidate in seen:
        candidate = f"{candidate}_{index:02d}"
    seen.add(candidate)
    return candidate


def parse_consistency(option) -> tuple[bool, dict]:
    if option is None or option is False:
        return False, dict(DEFAULT_THRESHOLDS)
    if option is True:
        return True, dict(DEFAULT_THRESHOLDS)
    if not isinstance(option, dict):
        raise ValueError("consistency must be a boolean or threshold object")
    unknown = set(option) - set(DEFAULT_THRESHOLDS)
    if unknown:
        raise ValueError(f"unsupported consistency fields {sorted(unknown)}")
    cfg = dict(DEFAULT_THRESHOLDS)
    for key in ("min_similarity", "min_back_similarity", "min_callout_similarity", "min_face_similarity"):
        if key in option and option[key] is not None:
            if not _is_num(option[key]) or not -1.0 <= float(option[key]) <= 1.0:
                raise ValueError(f"consistency.{key} must be in [-1, 1]")
            cfg[key] = float(option[key])
        elif key in option and option[key] is None:
            cfg[key] = None
    for key, hi in (
        ("max_height_drift", 1.0),
        ("max_raw_height_drift", 2.0),
        ("max_palette_drift", 2.0),
        ("max_appendage_drift", 1.0),
    ):
        if key in option:
            if option[key] is None and key == "max_raw_height_drift":
                cfg[key] = None
                continue
            if not _is_num(option[key]) or not 0.0 <= float(option[key]) <= hi:
                raise ValueError(f"consistency.{key} must be in [0, {hi}]")
            cfg[key] = float(option[key])
    if "device" in option:
        if option["device"] not in ("auto", "cpu", "cuda"):
            raise ValueError("consistency.device must be auto, cpu or cuda")
        cfg["device"] = option["device"]
    return True, cfg


def validate_views_list(views, *, has_base: bool = False, step_prompt: str = "") -> list[str]:
    if not isinstance(views, list) or not (1 <= len(views) <= 32):
        raise ValueError("views needs 1..32 view objects")
    if not has_base and len(views) < 1:
        raise ValueError("views must not be empty")
    names: list[str] = []
    seen: set[str] = set()
    for item in views:
        if not isinstance(item, dict):
            raise ValueError("each view in views must be an object")
        extra = set(item) - VIEW_KEYS
        if extra:
            raise ValueError(f"unsupported view fields {sorted(extra)}")
        name = item.get("name")
        if not isinstance(name, str) or not VIEW_NAME_RE.fullmatch(name) or name in RESERVED_VIEW_NAMES:
            raise ValueError(f"invalid or reserved view name {name!r}")
        if name in seen:
            raise ValueError(f"duplicate view name {name!r}")
        seen.add(name)
        names.append(name)
        if "yaw" in item and (not _is_num(item["yaw"]) or not -360.0 <= float(item["yaw"]) <= 360.0):
            raise ValueError("view yaw must be in -360..360")
        if "pitch" in item and (not _is_num(item["pitch"]) or not -89.0 <= float(item["pitch"]) <= 89.0):
            raise ValueError("view pitch must be in -89..89")
        if "prompt" in item and (not isinstance(item["prompt"], str) or not item["prompt"].strip()):
            raise ValueError("view prompt must be nonempty text")
        if not step_prompt.strip() and not item.get("prompt", "").strip():
            raise ValueError(f"view {name!r} needs a prompt when step prompt is omitted")
        if "pose" in item and item["pose"] is not None and item["pose"] not in pose_lib.POSES:
            raise ValueError(f"choose view pose from {list(pose_lib.POSES)}")
        if "pose" in item and "keypoints" in item:
            raise ValueError("use one of pose or keypoints in a view")
        if "keypoints" in item:
            pts = item["keypoints"]
            if (not isinstance(pts, list) or len(pts) != 18
                    or any(not isinstance(p, list) or len(p) != 3
                           or not all(_is_num(v) and 0 <= v <= 1 for v in p) for p in pts)):
                raise ValueError("view keypoints needs 18 normalized [x,y,confidence] triples")
        if "figure_scale" in item and (not _is_num(item["figure_scale"]) or float(item["figure_scale"]) <= 0):
            raise ValueError("view figure_scale must be positive")
        if "size" in item:
            profiles.canvas_size({"kind": "image", "size": item["size"]})
        if "normalize" in item and type(item["normalize"]) is not bool:
            raise ValueError("view normalize must be boolean")
        if "seed" in item and (type(item["seed"]) is not int or not 0 <= item["seed"] < 2**63):
            raise ValueError("view seed must be a nonnegative 63-bit integer")
        part_sel = [k for k in ("mask", "box", "element") if item.get(k) is not None]
        if part_sel:
            if not has_base:
                raise ValueError(f"view {name!r} part edit ({part_sel}) requires base")
            if len(part_sel) > 1:
                raise ValueError(f"view {name!r} accepts at most one of mask, box or element")
            if "mask" in item and (not isinstance(item["mask"], str) or not item["mask"].strip()):
                raise ValueError("view mask must be a path")
            if "box" in item:
                import repaint
                if not repaint._valid_box(item["box"]):
                    raise ValueError("view box must be [x0, y0, x1, y1] integers")
            if "element" in item and (not isinstance(item["element"], str) or not item["element"].strip()):
                raise ValueError("view element must be nonempty text")
        if "feather" in item and (type(item["feather"]) is not int or not 0 <= item["feather"] <= 256):
            raise ValueError("view feather must be an integer in 0..256")
        if "context" in item and (not _is_num(item["context"]) or not 0 <= float(item["context"]) <= 4):
            raise ValueError("view context must be in 0..4")
    return names


def validate_recolor_list(entries) -> None:
    if not isinstance(entries, list) or not entries:
        raise ValueError("recolor needs a nonempty list of rules")
    names: set[str] = set()
    hex_re = re.compile(r"^#[0-9a-fA-F]{6}$")
    for item in entries:
        if not isinstance(item, dict):
            raise ValueError("each recolor rule must be an object")
        extra = set(item) - RECOLOR_KEYS
        if extra:
            raise ValueError(f"unsupported recolor fields {sorted(extra)}")
        name = item.get("name")
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("use distinct nonempty recolor names")
        names.add(name)
        if ("color" in item) == ("palette" in item):
            raise ValueError("supply exactly one of color or palette in recolor")
        colors = [item["color"]] if "color" in item else item["palette"]
        if (not isinstance(colors, list) or not 1 <= len(colors) <= 256
                or not all(isinstance(c, str) and hex_re.fullmatch(c) for c in colors)):
            raise ValueError("expected 1 to 256 #rrggbb colors")
        selectors = sum(k in item for k in ("mask", "masks", "source_color"))
        if selectors != 1:
            raise ValueError("supply exactly one of source_color, mask or masks in view recolor")
        if "mask" in item and (not isinstance(item["mask"], str) or not item["mask"].strip()):
            raise ValueError("recolor mask must be a path")
        if "masks" in item:
            masks = item["masks"]
            if (not isinstance(masks, dict) or not masks
                    or not all(isinstance(k, str) and VIEW_NAME_RE.fullmatch(k)
                               and isinstance(v, str) and v.strip() for k, v in masks.items())):
                raise ValueError("recolor masks must map view names to image paths")
        if "source_color" in item:
            src = [item["source_color"]] if isinstance(item["source_color"], str) else item["source_color"]
            if (not isinstance(src, list) or not 1 <= len(src) <= 16
                    or not all(isinstance(c, str) and hex_re.fullmatch(c) for c in src)):
                raise ValueError("source_color must be a #rrggbb color or list of 1..16 #rrggbb swatches")
        if "tolerance" in item:
            if not _is_num(item["tolerance"]) or not 0.0 < float(item["tolerance"]) <= 1.0:
                raise ValueError("recolor tolerance must be in (0, 1]")
        if "bounds" in item:
            b = item["bounds"]
            if (not isinstance(b, list) or len(b) != 4 or not all(_is_num(v) for v in b)
                    or not (0.0 <= b[0] < b[2] <= 1.0 and 0.0 <= b[1] < b[3] <= 1.0)):
                raise ValueError("recolor bounds must be [x0, y0, x1, y1] in 0..1")
        if "views" in item:
            vlist = item["views"]
            if (not isinstance(vlist, list) or not vlist
                    or not all(isinstance(v, str) and VIEW_NAME_RE.fullmatch(v) for v in vlist)):
                raise ValueError("recolor views must be a nonempty list of view names")
        if "preserve_luminance" in item and type(item["preserve_luminance"]) is not bool:
            raise ValueError("preserve_luminance must be boolean")


def validate_step(job: dict) -> None:
    """Validate character-sheet options on image/character or pose."""
    has_views = "views" in job
    has_base = "base" in job
    has_recolor = "recolor" in job
    if "yaw" in job:
        if not _is_num(job["yaw"]) or not -360.0 <= float(job["yaw"]) <= 360.0:
            raise ValueError("yaw must be in -360..360")
    if "consistency" in job:
        parse_consistency(job["consistency"])
    if has_base and (not isinstance(job["base"], str) or not job["base"].strip()):
        raise ValueError("base must be a views.json path or @step reference")
    if has_recolor and not has_base:
        raise ValueError("view recolor requires base")
    if has_recolor and has_views:
        raise ValueError("use either views or recolor with base, not both")
    if has_base and not (has_views or has_recolor):
        raise ValueError("base requires views (to regenerate) or recolor")
    if has_views:
        if job.get("batch_size", 1) != 1:
            raise ValueError("views produces one view set per step (omit batch_size)")
        validate_views_list(job["views"], has_base=has_base, step_prompt=job.get("prompt", ""))
    if has_recolor:
        if job.get("batch_size", 1) != 1:
            raise ValueError("recolor produces one view set per step")
        validate_recolor_list(job["recolor"])


def iter_paths(job: dict):
    """Yield (owner, key) path fields inside design_views options for planning/chaining."""
    if "base" in job and isinstance(job["base"], str):
        yield job, "base"
    for item in job.get("views", ()) if isinstance(job.get("views"), list) else ():
        if isinstance(item, dict) and isinstance(item.get("mask"), str):
            yield item, "mask"
    for item in job.get("recolor", ()) if isinstance(job.get("recolor"), list) else ():
        if not isinstance(item, dict):
            continue
        if "mask" in item and isinstance(item["mask"], str):
            yield item, "mask"
        if isinstance(item.get("masks"), dict):
            for k, val in item["masks"].items():
                if isinstance(val, str):
                    yield item["masks"], k


# ---------------------------------------------------------------------------
# Color math (sRGB <-> Oklab) and foreground silhouette extraction
# ---------------------------------------------------------------------------

def srgb_to_oklab(rgb_u8):
    import numpy as np
    from checks import colour

    return colour.srgb_to_oklab(rgb_u8, scale="byte", dtype=np.float32)


def _remove_small_specks(mask, min_ratio: float = 0.0005):
    from checks import figure as fig

    return fig.clean_mask(mask, min_ratio=min_ratio, min_px=16, relative_to="foreground", keep_largest=True)


def extract_foreground(rgba, *, cutout_opaque: bool = False):
    """Return (cleaned_rgba, fg_bool_mask, bg_rgb_tuple_or_None)."""
    from checks import figure as fig

    return fig.extract_foreground(rgba, cutout_opaque=cutout_opaque)


def silhouette_info(mask) -> dict:
    import numpy as np

    h, w = mask.shape[:2]
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return {
            "empty": True,
            "bbox": [0, 0, w, h],
            "width_px": 0,
            "height_px": 0,
            "axis_x": w / 2.0,
            "ground_y": float(h),
            "touches_edge": False,
        }
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bh = y1 - y0
    # Estimate body vertical rotation axis from torso-to-ankle band [25%..90%]
    band_y0 = y0 + int(bh * 0.25)
    band_y1 = max(band_y0 + 1, y0 + int(bh * 0.90))
    _, band_xs = np.nonzero(mask[band_y0:band_y1, :])
    axis_x = float(np.median(band_xs) + 0.5) if len(band_xs) else 0.5 * (x0 + x1)
    touches_edge = (x0 == 0 or y0 == 0 or x1 == w or y1 == h)
    return {
        "empty": False,
        "bbox": [x0, y0, x1, y1],
        "width_px": x1 - x0,
        "height_px": bh,
        "axis_x": axis_x,
        "ground_y": float(y1),
        "touches_edge": bool(touches_edge),
    }


def normalize_figure(
    rgba,
    target_size: tuple[int, int],
    *,
    figure_height_px: int,
    ground_y_px: int,
    center_x_px: int,
    cutout_opaque: bool = False,
):
    """Scale and plant a character view to exact target silhouette height and ground line."""
    import numpy as np

    tw, th = target_size
    cleaned, mask, bg_rgb = extract_foreground(rgba, cutout_opaque=cutout_opaque)
    raw_info = silhouette_info(mask)
    if not raw_info["empty"] and raw_info["height_px"] >= 32:
        raw_info["inner_height_px"] = _measure_inner_figure(cleaned, mask)[0]
    import transform
    if raw_info["empty"] or raw_info["height_px"] < 4:
        arr_out = cleaned
        if (cleaned.shape[1], cleaned.shape[0]) != (tw, th):
            arr_out = transform.resize(transform.Raster(cleaned, "RGBA"), (tw, th), filter="lanczos")[0].px
        return np.asarray(arr_out, dtype=np.uint8), raw_info, raw_info

    # Height to the figure size, width capped at the canvas less 4 px a side, axis on centre_x, feet on
    # the ground line, kept 2 px inside horizontally.
    x0, y0, x1, y1 = (int(v) for v in raw_info["bbox"])
    fill = [*map(int, bg_rgb), 255] if bg_rgb is not None else "transparent"
    out_arr, _ = transform.fit_rgba(
        cleaned, (tw, th), content=[x0, y0, x1, y1], scale=figure_height_px / float(y1 - y0),
        max_size=[max(8, tw - 8), None], axis=float(raw_info["axis_x"]), at_x=float(center_x_px),
        ground=float(ground_y_px), clamp=[2, 0], background=fill, composite="over" if bg_rgb is None else "replace")
    _, final_mask, _ = extract_foreground(out_arr, cutout_opaque=False)
    final_info = silhouette_info(final_mask)
    return out_arr, raw_info, final_info


# ---------------------------------------------------------------------------
# Sheet assembly
# ---------------------------------------------------------------------------

def assemble_sheet(
    items: list[tuple[str, object]],
    out_path: Path,
    *,
    columns: int | None = None,
    ground_y_px: int | None = None,
    figure_height_px: int | None = None,
) -> Path:
    """Assemble labeled view or expression PNGs into a clean review contact sheet."""
    import compose

    return compose.assemble_sheet(
        items,
        out_path,
        columns=columns,
        ground_y_px=ground_y_px,
        figure_height_px=figure_height_px,
    )


# ---------------------------------------------------------------------------
# Consistency report (DINOv3 figure + face-region similarity, silhouette height, Oklab palette)
# ---------------------------------------------------------------------------

def _head_crop_rgba(rgba, mask, face_box=None):
    import numpy as np

    h, w = rgba.shape[:2]
    if face_box is not None:
        fx, fy, fw, fh = face_box
        x0 = max(0, min(w - 1, int(fx)))
        y0 = max(0, min(h - 1, int(fy)))
        x1 = max(x0 + 1, min(w, int(fx + fw)))
        y1 = max(y0 + 1, min(h, int(fy + fh)))
        return rgba[y0:y1, x0:x1]
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return rgba[: max(1, h // 3), :]
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bh = max(1, y1 - y0)
    hy0 = y0
    hy1 = min(h, y0 + max(16, int(round(bh * 0.25))))
    _, hxs = np.nonzero(mask[hy0:hy1, :])
    if len(hxs):
        hx0, hx1 = int(hxs.min()), int(hxs.max()) + 1
    else:
        hx0, hx1 = int(xs.min()), int(xs.max()) + 1
    cx = 0.5 * (hx0 + hx1)
    cy = 0.5 * (hy0 + hy1)
    half = 0.58 * max(hx1 - hx0, hy1 - hy0, 16)
    cx0 = max(0, int(round(cx - half)))
    cx1 = min(w, max(cx0 + 1, int(round(cx + half))))
    cy0 = max(0, int(round(cy - half)))
    cy1 = min(h, max(cy0 + 1, int(round(cy + half))))
    return rgba[cy0:cy1, cx0:cx1]


def _subject_crop_rgba(rgba, mask):
    import numpy as np

    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return rgba
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    return rgba[y0:y1, x0:x1]


def _palette_sample_oklab(rgba, mask, max_samples: int = 512):
    import numpy as np

    pixels = rgba[:, :, :3][mask]
    if len(pixels) == 0:
        pixels = rgba[:, :, :3].reshape(-1, 3)
    if len(pixels) > max_samples:
        idx = np.linspace(0, len(pixels) - 1, max_samples, dtype=np.int64)
        pixels = pixels[idx]
    return srgb_to_oklab(pixels)


def palette_distance(lab_a, lab_b) -> tuple[float, float]:
    """Return (palette_drift, palette_match) using deterministic bidirectional Oklab nearest-color distance."""
    import numpy as np

    if len(lab_a) == 0 or len(lab_b) == 0:
        return 0.0, 1.0
    diff = lab_a[:, None, :] - lab_b[None, :, :]
    dist2 = np.einsum("ijk,ijk->ij", diff, diff)
    d_ab = float(np.sqrt(np.maximum(0.0, dist2.min(axis=1))).mean())
    d_ba = float(np.sqrt(np.maximum(0.0, dist2.min(axis=0))).mean())
    drift = 0.5 * (d_ab + d_ba)
    match = max(0.0, 1.0 - drift / 0.25)
    return round(drift, 4), round(match, 4)


def _oklab_quantile_emd(lab_a, lab_b) -> float:
    """Marginal Wasserstein-1 (sorted quantile) + chroma distribution distance in Oklab."""
    import numpy as np

    if len(lab_a) == 0 or len(lab_b) == 0:
        return 0.0
    q = np.linspace(0.0, 100.0, 65)
    qa = np.percentile(lab_a, q, axis=0)
    qb = np.percentile(lab_b, q, axis=0)
    ca = np.percentile(np.hypot(lab_a[:, 1], lab_a[:, 2]), q)
    cb = np.percentile(np.hypot(lab_b[:, 1], lab_b[:, 2]), q)
    d_lab = float(np.sqrt(((qa - qb) ** 2).sum(axis=-1)).mean())
    d_c = float(np.abs(ca - cb).mean())
    return d_lab + 0.5 * d_c


def _outfit_band_palette_distance(rgba_ref, mask_ref, rgba_view, mask_view) -> tuple[float, float]:
    """Max Oklab Wasserstein-1 drift across torso (18..48%), hips/legs (48..78%), and footwear (78..100%)."""
    import numpy as np

    bands = ((0.18, 0.48), (0.48, 0.78), (0.78, 1.00))
    drifts = []
    for r0, r1 in bands:
        samples = []
        for rgba, mask in ((rgba_ref, mask_ref), (rgba_view, mask_view)):
            ys = np.nonzero(mask)[0]
            y0, y1 = (int(ys.min()), int(ys.max()) + 1) if len(ys) else (0, rgba.shape[0])
            sp = max(1, y1 - y0)
            s0, s1 = y0 + int(round(r0 * sp)), max(y0 + int(round(r0 * sp)) + 1, y0 + int(round(r1 * sp)))
            sub_m = mask[s0:s1]
            pts = _palette_sample_oklab(rgba[s0:s1], sub_m) if sub_m.any() else _palette_sample_oklab(rgba, mask)
            samples.append(pts)
        drifts.append(_oklab_quantile_emd(samples[0], samples[1]))
    drift = max(drifts) if drifts else 0.0
    match = max(0.0, 1.0 - drift / 0.35)
    return round(drift, 4), round(match, 4)


def _callout_palette_distance(ref_lab, callout_lab) -> tuple[float, float]:
    """Unidirectional Oklab coverage distance: every colour in a part callout should belong to the character."""
    import numpy as np

    if len(ref_lab) == 0 or len(callout_lab) == 0:
        return 0.0, 1.0
    diff = callout_lab[:, None, :] - ref_lab[None, :, :]
    dist2 = np.einsum("ijk,ijk->ij", diff, diff)
    drift = float(np.sqrt(np.maximum(0.0, dist2.min(axis=1))).mean())
    match = max(0.0, 1.0 - drift / 0.25)
    return round(drift, 4), round(match, 4)


def _measure_inner_figure(rgba, fg_mask) -> tuple[int, float]:
    """Return (true_inner_height_px, bbox_fill_ratio) after stripping any baked studio card inside fg_mask."""
    import cv2
    import numpy as np

    ys, xs = np.nonzero(fg_mask)
    if len(ys) == 0:
        return 0, 0.0
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    bh, bw = y1 - y0, x1 - x0
    fill = float(fg_mask[y0:y1, x0:x1].mean())
    if bh < 32 or bw < 24:
        return bh, round(fill, 4)
    sub_rgb = rgba[y0:y1, x0:x1, :3]
    sub_fg = fg_mask[y0:y1, x0:x1]
    lab = srgb_to_oklab(sub_rgb)
    bmask = np.zeros((bh, bw), dtype=bool)
    pad = min(3, max(1, bh // 32))
    bmask[:pad, :] = bmask[-pad:, :] = bmask[:, :pad] = bmask[:, -pad:] = True
    valid_b = bmask & sub_fg
    bg = ~sub_fg
    if int(valid_b.sum()) >= max(16, int(0.18 * bmask.sum())):
        bpts = lab[valid_b]
        for q in (10, 50, 90):
            c = np.percentile(bpts, q, axis=0)
            inliers = np.linalg.norm(bpts - c, axis=-1) <= 0.06
            if float(inliers.mean()) >= 0.20:
                c_med = np.median(bpts[inliers], axis=0)
                cand = (np.linalg.norm(lab - c_med, axis=-1) <= 0.08).astype(np.uint8)
                _, lbl = cv2.connectedComponents(cand, connectivity=4)
                bids = set(np.unique(lbl[bmask])) - {0}
                if bids:
                    bg |= np.isin(lbl, list(bids))
    inner = ~bg
    opened = cv2.morphologyEx(inner.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    cleaned = _remove_small_specks(opened, min_ratio=0.005)
    iy = np.nonzero(cleaned)[0]
    true_h = int(iy.max() - iy.min() + 1) if len(iy) else bh
    return true_h, round(fill, 4)


def _neck_multi_lobe_ratio(mask) -> float:
    """Fraction of neck-band scanlines (13.5..20.5% of height) containing >=2 separated horizontal runs."""
    import numpy as np

    ys = np.nonzero(mask)[0]
    if len(ys) == 0:
        return 0.0
    y0, y1 = int(ys.min()), int(ys.max())
    sp = y1 - y0
    if sp < 48:
        return 0.0
    min_run = max(3, int(round(sp * 0.004)))
    multi = 0
    total = 0
    for yr in np.linspace(0.135, 0.205, 25):
        ry = min(mask.shape[0] - 1, y0 + int(round(yr * sp)))
        row = mask[ry]
        if not row.any():
            continue
        total += 1
        padded = np.concatenate(([False], row, [False]))
        starts = np.nonzero(padded[1:] & ~padded[:-1])[0]
        ends = np.nonzero(~padded[1:] & padded[:-1])[0]
        runs = [1 for s, e in zip(starts, ends) if (e - s) >= min_run]
        if len(runs) >= 2:
            multi += 1
    return round(multi / max(1, total), 4)


def _reference_part_crops(rgba, mask) -> list:
    """Return 5 anatomical zone crops (head, torso, viewer-left hand, viewer-right hand, footwear) of a full figure."""
    import numpy as np

    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return [rgba]
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    fh, fw = max(4, y1 - y0), max(4, x1 - x0)
    return [
        rgba[y0 : y0 + max(1, int(0.24 * fh)), x0:x1],
        rgba[y0 + int(0.18 * fh) : y0 + max(2, int(0.58 * fh)), x0:x1],
        rgba[y0 + int(0.38 * fh) : y0 + max(2, int(0.62 * fh)), x0 : x0 + max(1, int(0.42 * fw))],
        rgba[y0 + int(0.38 * fh) : y0 + max(2, int(0.62 * fh)), min(x1 - 1, x0 + int(0.58 * fw)) : x1],
        rgba[min(y1 - 1, y0 + int(0.76 * fh)) : y1, x0:x1],
    ]


def evaluate_consistency(
    entries: list[dict],
    *,
    reference_rgba=None,
    reference_name: str | None = None,
    face_box: list[int] | None = None,
    enable_embeddings: bool = False,
    thresholds: dict | None = None,
    embed_fn=None,
    weights_path: Path | None = None,
) -> dict:
    """Compute per-view DINO/face similarity, pre-normalization silhouette height match and palette match, flagging drift.

    Each entry in `entries` has:
      name, rgba (HxWx4 uint8), normalized (bool), yaw (float),
      raw_info (dict), final_info (dict).
    """
    import numpy as np

    cfg = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    if not entries:
        raise ValueError("consistency needs at least one view")

    masks = [extract_foreground(e["rgba"])[1] for e in entries]
    if reference_rgba is not None:
        ref_arr = reference_rgba
        _, ref_mask, _ = extract_foreground(ref_arr)
        ref_info = silhouette_info(ref_mask)
        ref_raw_h = float(ref_info["height_px"] or 1.0)
        ref_raw_ratio = ref_raw_h / max(1.0, float(ref_arr.shape[0]))
        ref_label = reference_name or "reference"
    else:
        ref_arr = entries[0]["rgba"]
        ref_mask = masks[0]
        ref_raw_h = float(entries[0]["raw_info"]["height_px"] or 1.0)
        ref_raw_ratio = ref_raw_h / max(1.0, float(ref_arr.shape[0]))
        ref_label = reference_name or entries[0]["name"]

    ref_lab = _palette_sample_oklab(ref_arr, ref_mask)
    any_callout = any(not bool(e.get("normalized", True)) or bool(e.get("is_callout", False)) for e in entries)

    # Pre-measure true pre-normalization figure heights, delivered inner-figure heights & neck multi-lobe ratios
    inner_stats = [_measure_inner_figure(e["rgba"], m) for e, m in zip(entries, masks)]
    eff_raw_heights: list[float] = []
    eff_raw_ratios: list[float] = []
    inner_final_ratios: list[float] = []
    lobe_ratios: list[float] = []
    for (e, m), (inner_h, _) in zip(zip(entries, masks), inner_stats):
        final_h = float(e["final_info"]["height_px"] or 1.0)
        raw_h = float(e["raw_info"].get("inner_height_px") or e["raw_info"]["height_px"] or 0.0)
        raw_canvas_h = float(e.get("raw_canvas_h") or e["rgba"].shape[0] or 1.0)
        if final_h > 0 and inner_h > 0 and inner_h < 0.92 * final_h:
            eff_h = min(raw_h, float(e["raw_info"]["height_px"] or raw_h) * (inner_h / final_h))
        else:
            eff_h = raw_h
        eff_raw_heights.append(eff_h)
        eff_raw_ratios.append(eff_h / max(1.0, raw_canvas_h))
        eff_inner_final = float(inner_h if inner_h > 0 else final_h)
        inner_final_ratios.append(eff_inner_final / max(1.0, float(e["rgba"].shape[0] or 1.0)))
        lobe_ratios.append(_neck_multi_lobe_ratio(m) if (e.get("normalized", True) and not e.get("allow_edge_contact")) else 0.0)

    # Intra-set baseline height ratios from the first normalized view in the set (usually front at 0 deg)
    norm_indices = [i for i, e in enumerate(entries) if e.get("normalized", True)]
    base_set_ratio = eff_raw_ratios[norm_indices[0]] if norm_indices and eff_raw_ratios[norm_indices[0]] > 0 else ref_raw_ratio
    base_inner_final_ratio = (
        inner_final_ratios[norm_indices[0]]
        if norm_indices and inner_final_ratios[norm_indices[0]] > 0
        else (float(ref_raw_h) / max(1.0, float(ref_arr.shape[0])))
    )

    # Baseline neck multi-lobe ratio from front/back anchor views (yaw near 0 or 180)
    anchor_lobes = [
        lobe_ratios[i]
        for i, e in enumerate(entries)
        if e.get("normalized", True)
        and not e.get("allow_edge_contact")
        and (min(float(e.get("yaw", 0.0)) % 360.0, 360.0 - (float(e.get("yaw", 0.0)) % 360.0)) <= 20.0
             or abs((float(e.get("yaw", 0.0)) % 360.0) - 180.0) <= 20.0)
    ]
    base_lobe = max(anchor_lobes) if anchor_lobes else (max(lobe_ratios) if lobe_ratios else 0.0)

    model_name = None
    device_used = None
    sims = [None] * len(entries)
    full_sims = [None] * len(entries)
    face_sims = [None] * len(entries)

    if enable_embeddings:
        import dircheck

        if embed_fn is None:
            wpath = Path(weights_path) if weights_path is not None else dircheck.find_dinov3_weights()
            if wpath is None or not wpath.is_file():
                raise FileNotFoundError(
                    "consistency=true requires models/clip_vision/dino_v3_vit_l.safetensors"
                )
            model_name = wpath.name

            def _run_dino(crops):
                return dircheck._compute_dinov3_embeddings(crops, wpath, device_pref=cfg["device"])

            runner = _run_dino
        else:
            model_name = "custom"
            runner = embed_fn

        ref_full = _subject_crop_rgba(ref_arr, ref_mask)
        ref_head = _head_crop_rgba(ref_arr, ref_mask, face_box=face_box)
        part_crops = _reference_part_crops(ref_arr, ref_mask) if any_callout else []
        batch_crops = [ref_full, ref_head, *part_crops]
        offset = len(batch_crops)
        for e, m in zip(entries, masks):
            batch_crops.append(_subject_crop_rgba(e["rgba"], m))
            batch_crops.append(_head_crop_rgba(e["rgba"], m, face_box=face_box if not e.get("is_callout") else None))
        embeddings, device_used = runner(batch_crops)
        ref_full_emb = embeddings[0]
        ref_head_emb = embeddings[1]
        ref_part_embs = [embeddings[2 + k] for k in range(len(part_crops))]
        for idx, e in enumerate(entries):
            v_full = embeddings[offset + 2 * idx]
            v_head = embeddings[offset + 2 * idx + 1]
            f_sim = float(np.clip(np.dot(ref_full_emb, v_full), -1.0, 1.0))
            full_sims[idx] = round(f_sim, 4)
            if not e.get("normalized", True) or e.get("is_callout"):
                best_part = max([f_sim, *(float(np.clip(np.dot(pe, v_full), -1.0, 1.0)) for pe in ref_part_embs)])
                sims[idx] = round(best_part, 4)
            else:
                sims[idx] = full_sims[idx]
            face_sims[idx] = round(float(np.clip(np.dot(ref_head_emb, v_head), -1.0, 1.0)), 4)

    per_view = {}
    drifted_views: list[str] = []

    for idx, (e, m) in enumerate(zip(entries, masks)):
        name = e["name"]
        is_norm = bool(e.get("normalized", True))
        is_portrait = bool(e.get("allow_edge_contact", False))
        yaw = float(e.get("yaw", 0.0)) % 360.0
        face_visible = is_norm and not (115.0 <= yaw <= 245.0)
        inner_h, bbox_fill = inner_stats[idx]

        final_h = float(e["final_info"]["height_px"])
        eff_raw_h = eff_raw_heights[idx]
        raw_ratio = eff_raw_ratios[idx]
        raw_h_drift = abs(raw_ratio - base_set_ratio) / max(1e-4, base_set_ratio) if is_norm else 0.0
        inner_h_drift = abs(inner_final_ratios[idx] - base_inner_final_ratio) / max(1e-4, base_inner_final_ratio) if is_norm else 0.0
        h_drift = round(max(raw_h_drift, inner_h_drift), 4) if is_norm else 0.0
        h_match = round(max(0.0, 1.0 - h_drift), 4) if is_norm else None
        ext_raw_drift = round(abs(raw_ratio - ref_raw_ratio) / max(1e-4, ref_raw_ratio), 4) if is_norm else None

        if is_norm and not is_portrait:
            p_drift, p_match = _outfit_band_palette_distance(ref_arr, ref_mask, e["rgba"], m)
        elif not is_norm:
            lab = _palette_sample_oklab(e["rgba"], m)
            p_drift, p_match = _callout_palette_distance(ref_lab, lab)
        else:
            lab = _palette_sample_oklab(e["rgba"], m)
            p_drift, p_match = palette_distance(ref_lab, lab)

        flags: list[str] = []
        if is_norm:
            if e["raw_info"]["empty"]:
                flags.append("empty_silhouette")
            elif e["raw_info"]["touches_edge"] and not is_portrait:
                flags.append("clipped_silhouette")
            if not is_portrait:
                w_ratio = float(e["final_info"]["width_px"]) / max(1.0, float(e["rgba"].shape[1]))
                if (bbox_fill > 0.74 and w_ratio > 0.50) or (final_h > 0 and 0 < inner_h < 0.88 * final_h):
                    flags.append("baked_backdrop")
                if (cfg["max_appendage_drift"] is not None
                        and base_lobe < 0.08
                        and (lobe_ratios[idx] - base_lobe) > cfg["max_appendage_drift"]):
                    flags.append("silhouette_appendage_drift")
            if h_drift > cfg["max_height_drift"]:
                flags.append("height_drift")
            if cfg["max_raw_height_drift"] is not None and ext_raw_drift is not None and ext_raw_drift > cfg["max_raw_height_drift"]:
                flags.append("raw_scale_drift")
        p_limit = cfg["max_palette_drift"] if is_norm else min(cfg["max_palette_drift"], 0.065)
        if p_drift > p_limit:
            flags.append("palette_drift")
        if enable_embeddings:
            if not is_norm:
                min_sim = cfg["min_callout_similarity"]
            elif face_visible:
                min_sim = cfg["min_similarity"]
            else:
                min_sim = cfg["min_back_similarity"]
            if min_sim is not None and sims[idx] is not None and sims[idx] < min_sim:
                flags.append("similarity_drift")
            if face_visible and cfg["min_face_similarity"] is not None and face_sims[idx] is not None and face_sims[idx] < cfg["min_face_similarity"]:
                flags.append("face_similarity_drift")

        drifted = len(flags) > 0
        if drifted:
            drifted_views.append(name)
        measured_h_px = (
            int(round(inner_h))
            if (is_norm and final_h > 0 and 0 < inner_h < 0.92 * final_h)
            else (int(round(eff_raw_h)) if is_norm else int(round(final_h)))
        )
        per_view[name] = {
            "similarity": sims[idx],
            **({"full_similarity": full_sims[idx]} if not is_norm else {}),
            "face_similarity": face_sims[idx],
            "face_visible": face_visible,
            "height_px": measured_h_px,
            "inner_height_px": int(round(inner_h)) if is_norm else None,
            "normalized_height_px": int(round(final_h)) if is_norm else None,
            "raw_height_px": int(round(eff_raw_h)),
            "height_match": h_match,
            "height_drift": h_drift if is_norm else None,
            "palette_match": p_match,
            "palette_drift": p_drift,
            "drifted": drifted,
            "flags": flags,
        }

    return {
        "reference": ref_label,
        "embedding_model": model_name,
        "device": device_used,
        "thresholds": {k: v for k, v in cfg.items() if k != "device"},
        "ok": len(drifted_views) == 0,
        "drifted_views": drifted_views,
        "views": per_view,
    }


# ---------------------------------------------------------------------------
# Base resolution & deterministic multi-view outfit recoloring
# ---------------------------------------------------------------------------

def load_base_record(base_path: Path) -> tuple[Path, dict]:
    """Read an existing views.json (or multiview frames.json) and return (folder, views_record)."""
    if base_path.is_dir():
        candidate = base_path / "views.json"
        if not candidate.is_file():
            candidate = base_path / "frames.json"
    else:
        candidate = base_path
    if not candidate.is_file():
        raise ValueError(f"missing base views record: {base_path}")
    folder = candidate.parent
    doc = json.loads(candidate.read_text(encoding="utf-8-sig"))
    if doc.get("schema") == SCHEMA and isinstance(doc.get("views"), list):
        return folder, doc
    # Also accept raw multiview frames.json so part edits work seamlessly on legacy multiview steps.
    if "angles" in doc and "size" in doc:
        seen: set[str] = set()
        views = []
        for idx, ang in enumerate(doc["angles"]):
            vname = angle_name(ang, idx, seen)
            named_file = folder / f"{vname}.png"
            seq_file = folder / "frames" / f"{idx:04d}.png"
            rel = f"{vname}.png" if named_file.is_file() else f"frames/{idx:04d}.png"
            views.append({
                "name": vname,
                "file": rel,
                "yaw": float(ang),
                "pitch": float(doc.get("elevation", 0.0)),
                "size": list(doc["size"]),
                "normalized": named_file.is_file(),
            })
        w, h = doc["size"]
        fig_h = int(round(h * 0.86))
        synth = {
            "schema": SCHEMA,
            "reference": views[0]["file"],
            "sheet": "sheet.png",
            "camera": {
                "projection": "orthographic",
                "up": "+Y",
                "forward": "+Z",
                "orbit": "ccw",
                "yaw_90_side": "left",
                "elevation_deg": float(doc.get("elevation", 0.0)),
                "ortho_scale": 2.0,
            },
            "scale": {
                "canvas": [w, h],
                "figure_height_px": fig_h,
                "ground_y_px": int(round(h * 0.95)),
                "center_x_px": w // 2,
                "figure_height_ratio": 0.86,
                "pixels_per_unit": round(fig_h / 2.0, 2),
            },
            "views": views,
        }
        return folder, synth
    raise ValueError(f"expected an {SCHEMA} views.json record in {candidate}")


def _selection_weights(rgba, fg_mask, rule: dict, view_name: str, resolve):
    import numpy as np
    from PIL import Image, ImageColor

    h, w = rgba.shape[:2]
    if "mask" in rule or "masks" in rule:
        mask_ref = rule["mask"] if "mask" in rule else rule["masks"].get(view_name)
        if mask_ref is None:
            return np.zeros((h, w), dtype=np.float32)
        with Image.open(resolve(mask_ref)) as im:
            m = im.convert("L")
        if m.size != (w, h):
            raise ValueError(f"recolor mask for {view_name} must match view size {[w, h]}")
        weights = np.asarray(m, dtype=np.float32) / 255.0
    else:
        src = [rule["source_color"]] if isinstance(rule["source_color"], str) else rule["source_color"]
        swatches = np.array([ImageColor.getrgb(c) for c in src], dtype=np.uint8).reshape(-1, 1, 3)
        swatch_lab = srgb_to_oklab(swatches).reshape(-1, 3)
        pix_lab = srgb_to_oklab(rgba[:, :, :3])
        tol = float(rule.get("tolerance", 0.12))
        pix_c = np.hypot(pix_lab[:, :, 1], pix_lab[:, :, 2])
        best = np.full((h, w), np.inf, dtype=np.float32)
        for s_lab in swatch_lab:
            s_c = float(np.hypot(s_lab[1], s_lab[2]))
            dL = 0.65 * (pix_lab[:, :, 0] - s_lab[0])
            da = pix_lab[:, :, 1] - s_lab[1]
            db = pix_lab[:, :, 2] - s_lab[2]
            dC = 0.55 * (pix_c - s_c)
            dist = np.sqrt(dL * dL + da * da + db * db + dC * dC)
            best = np.minimum(best, dist)
        inner, outer = tol * 0.72, tol
        t = np.clip((outer - best) / max(1e-5, outer - inner), 0.0, 1.0)
        weights = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
        weights = np.where(fg_mask, weights, 0.0)

    if "bounds" in rule:
        bx0, by0, bx1, by1 = rule["bounds"]
        ix0, ix1 = int(round(bx0 * w)), int(round(bx1 * w))
        iy0, iy1 = int(round(by0 * h)), int(round(by1 * h))
        box_mask = np.zeros((h, w), dtype=bool)
        box_mask[iy0:iy1, ix0:ix1] = True
        weights = np.where(box_mask, weights, 0.0)
    return weights


def recolor_viewset(
    job: dict,
    dest: Path,
    resolve,
    *,
    write_frames: bool = False,
) -> tuple[Path, dict]:
    """Deterministically recolour outfit/part pixels across a base view set without changing identity."""
    import numpy as np
    from PIL import Image
    import recolour as rc

    base_dir, base_doc = load_base_record(resolve(job["base"]))
    rules = job["recolor"]
    check_cons, cons_cfg = parse_consistency(job.get("consistency", False))

    if write_frames:
        (dest / "frames").mkdir(exist_ok=True)

    out_views = []
    sheet_items = []
    cons_entries = []

    for idx, v in enumerate(base_doc["views"]):
        vname = v["name"]
        src_file = base_dir / v["file"]
        out_leaf = f"{vname}.png"
        dst_file = dest / out_leaf
        active_rules = [r for r in rules if "views" not in r or vname in r["views"]]
        if not active_rules:
            shutil.copyfile(src_file, dst_file)
            if write_frames:
                shutil.copyfile(src_file, dest / "frames" / f"{idx:04d}.png")
            with Image.open(dst_file) as im:
                arr = np.asarray(im.convert("RGBA"), dtype=np.uint8)
            _, fg_mask, _ = extract_foreground(arr)
            f_info = silhouette_info(fg_mask)
            out_views.append({**v, "file": out_leaf, "sha256": _sha256(dst_file),
                              "inherited": True, "changed_pixels": 0})
            sheet_items.append((vname, arr))
            r_info = {**f_info, "height_px": v.get("raw_silhouette_height_px", f_info["height_px"])}
            cons_entries.append({
                "name": vname, "rgba": arr, "normalized": v.get("normalized", True),
                "yaw": v.get("yaw", 0.0), "raw_info": r_info, "final_info": f_info,
            })
            continue

        with Image.open(src_file) as im:
            source_rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
        _, fg_mask, _ = extract_foreground(source_rgba)
        current = source_rgba.copy()
        total_changed = 0
        for rule in active_rules:
            item = dict(rule)
            item.setdefault("preserve_luminance", True)
            weights = _selection_weights(source_rgba, fg_mask, item, vname, resolve)
            active = weights > 1e-3
            if not active.any():
                continue
            pal = [item["color"]] if "color" in item else item["palette"]
            mapped = rc.map_colours(
                current[:, :, :3][active],
                pal,
                keep_shading=bool(item.get("preserve_luminance", True)),
                legacy_srgb_compat=True,
            ).astype(np.float32)
            orig = current[:, :, :3][active].astype(np.float32)
            w_col = weights[active][:, None]
            blended = np.rint(orig * (1.0 - w_col) + mapped * w_col).clip(0, 255).astype(np.uint8)
            current[:, :, :3][active] = blended
        # Preserve exact source alpha channel
        current[:, :, 3] = source_rgba[:, :, 3]
        changed_mask = (current != source_rgba).any(axis=-1)
        total_changed = int(changed_mask.sum())
        if total_changed == 0:
            shutil.copyfile(src_file, dst_file)
            inherited = True
        else:
            Image.fromarray(current, mode="RGBA").save(dst_file, format="PNG")
            inherited = False
        if write_frames:
            shutil.copyfile(dst_file, dest / "frames" / f"{idx:04d}.png")
        f_info = silhouette_info(fg_mask)
        out_views.append({
            **v,
            "file": out_leaf,
            "sha256": _sha256(dst_file),
            "inherited": inherited,
            "changed_pixels": total_changed,
        })
        sheet_items.append((vname, current))
        r_info = {**f_info, "height_px": v.get("raw_silhouette_height_px", f_info["height_px"])}
        cons_entries.append({
            "name": vname, "rgba": current, "normalized": v.get("normalized", True),
            "yaw": v.get("yaw", 0.0), "raw_info": r_info, "final_info": f_info,
        })

    scale = base_doc["scale"]
    any_norm = any(v.get("normalized", True) for v in out_views)
    assemble_sheet(
        sheet_items,
        dest / "sheet.png",
        ground_y_px=scale["ground_y_px"] if any_norm else None,
        figure_height_px=scale["figure_height_px"] if any_norm else None,
    )
    consistency = evaluate_consistency(
        cons_entries,
        enable_embeddings=check_cons,
        thresholds=cons_cfg,
    )
    record = {
        "schema": SCHEMA,
        "reference": out_views[0]["file"],
        "sheet": "sheet.png",
        "camera": {"orbit": "ccw", "yaw_90_side": "left", **base_doc["camera"]},
        "scale": scale,
        "views": out_views,
        "recolor": [r["name"] for r in rules],
        "consistency": consistency,
    }
    target = dest / "views.json"
    target.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return target, record


# ---------------------------------------------------------------------------
# Multi-view generation & single-view regeneration on image/character and pose
# ---------------------------------------------------------------------------

def build_single_view_step(job: dict, view_spec: dict, index: int, ref_path: str | None) -> dict:
    """Build a single-image visual step dict for one entry of `views`."""
    kind = job["kind"]
    step = {k: v for k, v in job.items()
            if k not in ("views", "base", "recolor", "consistency", "yaw", "pose", "keypoints")}
    base_prompt = job.get("prompt", "").strip()
    view_prompt = view_spec.get("prompt", "").strip()
    if base_prompt and view_prompt:
        step["prompt"] = f"{base_prompt} {view_prompt}"
    else:
        step["prompt"] = view_prompt or base_prompt
    step["seed"] = view_spec.get("seed", job["seed"] + index)
    if "size" in view_spec:
        step.pop("width", None)
        step.pop("height", None)
        step["size"] = view_spec["size"]
    if "figure_scale" in view_spec:
        step["figure_scale"] = view_spec["figure_scale"]

    # Attach pose / keypoints / yaw skeleton if requested on the view or step
    if "keypoints" in view_spec:
        step["keypoints"] = view_spec["keypoints"]
    elif "pose" in view_spec:
        if view_spec["pose"] is not None:
            step["pose"] = view_spec["pose"]
    elif "pose" in job and view_spec.get("normalize", True):
        step["pose"] = job["pose"]
    elif "keypoints" in job and view_spec.get("normalize", True):
        step["keypoints"] = job["keypoints"]

    if "pose" in step and ("yaw" in view_spec or "yaw" in job):
        step["yaw"] = view_spec.get("yaw", job.get("yaw", 0.0))

    if ref_path is not None:
        if kind == "pose":
            step.setdefault("reference", ref_path)
            step.setdefault("reference_fit", "pad")
        else:
            engine = step.get("engine", profiles.default_engine(step))
            if engine == "klein" and not step.get("input"):
                step["input"] = ref_path
    return step


def run_views(job: dict, dest: Path | None, resolve, render) -> Path:
    """Execute or preflight a multi-view turnaround, callout sheet, or part edit on image/pose."""
    import numpy as np
    from PIL import Image
    import visual

    if "recolor" in job:
        if dest is None:
            return None
        target, _ = recolor_viewset(job, dest, resolve)
        return target

    views_spec = job["views"]
    if dest is None:
        first_ref = job.get("input") or job.get("reference")
        single = build_single_view_step(job, views_spec[0], 0, first_ref)
        return visual.visual(single, None, resolve, render)

    default_size = (832, 1216) if job["kind"] == "pose" else profiles.IMAGE_SIZES.get(job["kind"], (1024, 1024))
    canvas_w, canvas_h = profiles.canvas_size(job, default_size)
    fig_ratio = float(job.get("figure_scale", 0.86))
    scale = {
        "canvas": [canvas_w, canvas_h],
        "figure_height_px": int(round(canvas_h * fig_ratio)),
        "ground_y_px": int(round(canvas_h * 0.95)),
        "center_x_px": canvas_w // 2,
        "figure_height_ratio": round(fig_ratio, 4),
        "pixels_per_unit": round(canvas_h * fig_ratio / 2.0, 2),
    }
    camera = {
        "projection": "orthographic",
        "up": "+Y",
        "forward": "+Z",
        "orbit": "ccw",
        "yaw_90_side": "left",
        "elevation_deg": 0.0,
        "ortho_scale": 2.0,
    }

    base_dir = None
    base_doc = None
    base_by_name: dict[str, dict] = {}
    if "base" in job:
        base_dir, base_doc = load_base_record(resolve(job["base"]))
        scale = dict(base_doc["scale"])
        camera = {**camera, **base_doc["camera"], "orbit": "ccw", "yaw_90_side": "left"}
        base_by_name = {v["name"]: v for v in base_doc["views"]}

    requested_by_name = {v["name"]: (i, v) for i, v in enumerate(views_spec)}
    if base_doc is not None:
        ordered_names = [v["name"] for v in base_doc["views"]]
        for v in views_spec:
            if v["name"] not in base_by_name:
                ordered_names.append(v["name"])
    else:
        ordered_names = [v["name"] for v in views_spec]

    ref_input_path: Path | None = None
    if job.get("input"):
        ref_input_path = resolve(job["input"])
    elif job.get("reference"):
        ref_input_path = resolve(job["reference"])
    elif base_doc is not None and base_dir is not None:
        ref_candidate = base_dir / base_doc["reference"]
        if ref_candidate.is_file():
            ref_input_path = ref_candidate

    scratch = dest / "_raw"
    scratch.mkdir(exist_ok=True)

    out_views = []
    sheet_items = []
    cons_entries = []

    for order_idx, vname in enumerate(ordered_names):
        out_leaf = f"{vname}.png"
        out_file = dest / out_leaf
        if vname not in requested_by_name:
            # Copy unchanged view byte-identically from base
            src_meta = base_by_name[vname]
            src_file = base_dir / src_meta["file"]
            shutil.copyfile(src_file, out_file)
            with Image.open(out_file) as im:
                arr = np.asarray(im.convert("RGBA"), dtype=np.uint8)
            _, fg_mask, _ = extract_foreground(arr)
            f_info = silhouette_info(fg_mask)
            out_views.append({
                **src_meta,
                "file": out_leaf,
                "sha256": _sha256(out_file),
                "inherited": True,
            })
            sheet_items.append((vname, arr))
            r_info = {**f_info, "height_px": src_meta.get("raw_silhouette_height_px", f_info["height_px"])}
            cons_entries.append({
                "name": vname,
                "rgba": arr,
                "normalized": src_meta.get("normalized", True),
                "is_callout": not src_meta.get("normalized", True),
                "yaw": src_meta.get("yaw", 0.0),
                "raw_info": r_info,
                "final_info": f_info,
            })
            continue

        req_idx, vspec = requested_by_name[vname]
        view_dir = scratch / vname
        view_dir.mkdir(exist_ok=True)
        is_part_edit = (
            base_doc is not None
            and base_dir is not None
            and vname in base_by_name
            and any(vspec.get(k) is not None for k in ("mask", "box", "element"))
        )
        single = build_single_view_step(
            job, vspec, req_idx,
            str(ref_input_path) if ref_input_path is not None else None,
        )
        if is_part_edit:
            import repaint

            src_meta = base_by_name[vname]
            src_file = base_dir / src_meta["file"]
            rp_step = {
                "id": f"{job.get('id', 'views')}_{vname}",
                "kind": "repaint",
                "engine": job.get("engine") or profiles.default_engine(job) or "klein",
                "input": str(src_file),
                "prompt": single["prompt"],
                "seed": int(single["seed"]),
                "context": float(vspec.get("context", 0.5)),
            }
            for k in ("mask", "box", "element", "feather"):
                if vspec.get(k) is not None:
                    rp_step[k] = vspec[k]
            for k in ("model", "variant", "offload", "steps", "cfg", "negative", "sampler", "scheduler", "style", "lora", "lora_weight"):
                if job.get(k) is not None:
                    rp_step[k] = job[k]
            if ref_input_path is not None and rp_step["engine"] in ("klein", "qwenedit", "sdxl"):
                rp_step["references"] = [str(ref_input_path)]
            raw_path = repaint.run_repaint(
                rp_step,
                view_dir,
                lambda p: Path(p) if Path(p).is_absolute() else resolve(p),
                render,
            )
            with Image.open(raw_path) as im:
                final_rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
            _, fg_mask, _ = extract_foreground(final_rgba, cutout_opaque=False)
            raw_info = final_info = silhouette_info(fg_mask)
            is_norm = bool(vspec.get("normalize", src_meta.get("normalized", True)))
        else:
            raw_path = visual.visual(single, view_dir, resolve, render)
            with Image.open(raw_path) as im:
                raw_rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)

            is_norm = bool(vspec.get("normalize", True))
            vw, vh = profiles.canvas_size(single, (canvas_w, canvas_h))
            if is_norm:
                v_fig_h = scale["figure_height_px"] if (vw, vh) == tuple(scale["canvas"]) else int(round(vh * fig_ratio))
                v_gnd_y = scale["ground_y_px"] if (vw, vh) == tuple(scale["canvas"]) else int(round(vh * 0.95))
                v_ctr_x = scale["center_x_px"] if (vw, vh) == tuple(scale["canvas"]) else vw // 2
                final_rgba, raw_info, final_info = normalize_figure(
                    raw_rgba,
                    (vw, vh),
                    figure_height_px=v_fig_h,
                    ground_y_px=v_gnd_y,
                    center_x_px=v_ctr_x,
                    cutout_opaque=bool(job.get("cutout", False)),
                )
            else:
                cleaned, fg_mask, _ = extract_foreground(raw_rgba, cutout_opaque=False)
                final_rgba = cleaned
                raw_info = final_info = silhouette_info(fg_mask)

        Image.fromarray(final_rgba, mode="RGBA").save(out_file, format="PNG")
        if ref_input_path is None and order_idx == 0:
            # First generated view becomes the single Klein/IP-Adapter reference for subsequent views
            ref_input_path = out_file

        yaw = float(vspec.get("yaw", job.get("yaw", 0.0)))
        pitch = float(vspec.get("pitch", 0.0))
        out_views.append({
            "name": vname,
            "file": out_leaf,
            "yaw": yaw,
            "pitch": pitch,
            "size": [int(final_rgba.shape[1]), int(final_rgba.shape[0])],
            "normalized": is_norm,
            "bbox": final_info["bbox"],
            "pivot": [round(final_info["axis_x"], 2), round(final_info["ground_y"], 2)],
            "silhouette_height_px": int(final_info["height_px"]),
            "raw_silhouette_height_px": int(raw_info["height_px"]),
            "seed": single["seed"],
            "sha256": _sha256(out_file),
            "inherited": False,
        })
        sheet_items.append((vname, final_rgba))
        cons_entries.append({
            "name": vname,
            "rgba": final_rgba,
            "normalized": is_norm,
            "is_callout": not is_norm,
            "yaw": yaw,
            "raw_info": raw_info,
            "final_info": final_info,
        })

    shutil.rmtree(scratch, ignore_errors=True)

    any_norm = any(v["normalized"] for v in out_views)
    assemble_sheet(
        sheet_items,
        dest / "sheet.png",
        ground_y_px=scale["ground_y_px"] if any_norm else None,
        figure_height_px=scale["figure_height_px"] if any_norm else None,
    )

    ref_rgba_for_cons = None
    ref_label_for_cons = None
    if job.get("input") or job.get("reference"):
        ref_src = resolve(job.get("input") or job["reference"])
        with Image.open(ref_src) as rim:
            ref_rgba_for_cons = np.asarray(rim.convert("RGBA"), dtype=np.uint8)
        ref_label_for_cons = ref_src.name

    check_cons, cons_cfg = parse_consistency(job.get("consistency", False))
    consistency = evaluate_consistency(
        cons_entries,
        reference_rgba=ref_rgba_for_cons,
        reference_name=ref_label_for_cons,
        enable_embeddings=check_cons,
        thresholds=cons_cfg,
    )

    record = {
        "schema": SCHEMA,
        "reference": out_views[0]["file"] if ref_label_for_cons is None else ref_label_for_cons,
        "sheet": "sheet.png",
        "camera": camera,
        "scale": scale,
        "views": out_views,
        "consistency": consistency,
    }
    target = dest / "views.json"
    target.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return target

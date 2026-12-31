"""Compose block (CPU, exact): stack layers ({image, mask?, x, y, z, blend, opacity, group?, protect?})
on a canvas in sRGB or linear light, handling straight and premultiplied alpha, isolated groups,
OpenRaster (.ora) round-trip, protected pixels, re-splitting visible layer contributions, masked-edit
finishing, and contact/turnaround sheet assembly.

Planning helpers (validate_layers, validate_step) use only the standard library.
Geometry/placement/windowing/resizing uses tools/artpipe/transform.py; colour-space math uses
tools/artpipe/checks/colour.py.
"""

from __future__ import annotations

import io
from itertools import count
import json
import math
from pathlib import Path
import re
from xml.etree import ElementTree as ET
import zipfile

SCHEMA = "artpipe.compose.layout/1"
EXT_URI = "urn:artpipe:layers:1"
EXT = "{" + EXT_URI + "}"
ET.register_namespace("artpipe", EXT_URI)

ORA_OPS = {
    "normal": "svg:src-over",
    "multiply": "svg:multiply",
    "screen": "svg:screen",
    "overlay": "svg:overlay",
    "add": "svg:plus",
    "darken": "svg:darken",
    "lighten": "svg:lighten",
    "color_dodge": "svg:color-dodge",
    "color_burn": "svg:color-burn",
    "hard_light": "svg:hard-light",
    "soft_light": "svg:soft-light",
    "difference": "svg:difference",
    "exclusion": "svg:exclusion",
}
ORA_TO_BLEND = {v: k for k, v in ORA_OPS.items()}

BLEND_ALIASES = {
    "src-over": "normal",
    "source-over": "normal",
    "plus": "add",
    "lighter": "add",
    "additive": "add",
    "additive-src-alpha": "add",
    "color-dodge": "color_dodge",
    "color-burn": "color_burn",
    "hard-light": "hard_light",
    "soft-light": "soft_light",
}
BLEND_MODES = tuple(ORA_OPS.keys())
SPACES = ("srgb", "linear")
ALPHA_MODES = ("straight", "premultiplied")

LAYER_KEYS = frozenset({
    "image",
    "input",
    "name",
    "mask",
    "x",
    "y",
    "at",
    "z",
    "blend",
    "opacity",
    "visible",
    "group",
    "groups",
    "group_ids",
    "protect",
    "alpha",
    "ops",
})
_HEX_RE = re.compile(r"^#([0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")


# ---------------------------------------------------------------- stdlib validation & normalization

def _is_int(v) -> bool:
    return type(v) is int


def _is_num(v) -> bool:
    return type(v) in (int, float) and math.isfinite(v)


def canonical_blend(mode: str) -> str:
    if not isinstance(mode, str):
        raise ValueError(f"blend mode must be a string in {list(BLEND_MODES)}")
    key = mode.strip().lower()
    key = BLEND_ALIASES.get(key, key)
    if key not in ORA_OPS:
        raise ValueError(f"unsupported blend mode {mode!r}; choose from {list(BLEND_MODES)}")
    return key


def _normalize_groups(layer: dict, where: str) -> list[str]:
    has_g = "group" in layer and layer["group"] is not None
    has_gs = "groups" in layer and layer["groups"] is not None
    if has_g and has_gs:
        g_list = [layer["group"]] if isinstance(layer["group"], str) else list(layer["group"])
        if g_list != list(layer["groups"]):
            raise ValueError(f"{where}: pass either group or groups, not conflicting values")
    raw = layer.get("groups") if has_gs else layer.get("group")
    if raw is None:
        return []
    if isinstance(raw, str):
        if not raw.strip():
            raise ValueError(f"{where}: group name must be nonempty text")
        return [raw]
    if isinstance(raw, (list, tuple)) and all(isinstance(s, str) and s.strip() for s in raw):
        return list(raw)
    raise ValueError(f"{where}: group/groups must be a nonempty string or list of nonempty strings")


def normalize_layer_spec(entry, index: int) -> dict:
    """Validate and normalize one layer spec dict (stdlib only for plan-time specs)."""
    where = f"layers[{index}]"
    if isinstance(entry, (str, Path)):
        entry = {"image": str(entry) if isinstance(entry, str) else entry}
    elif not isinstance(entry, dict):
        # Allow in-memory Raster / PIL Image / ndarray objects directly in Python API calls.
        entry = {"image": entry}
    unknown = set(entry.keys()) - LAYER_KEYS
    if unknown:
        raise ValueError(f"{where}: unknown layer fields {sorted(unknown)}")
    if "image" in entry and "input" in entry and entry["image"] != entry["input"]:
        raise ValueError(f"{where}: supply image (or legacy alias input), not both")
    img_ref = entry.get("image", entry["input"] if "input" in entry else None)
    if img_ref is None or (isinstance(img_ref, str) and not img_ref.strip()):
        raise ValueError(f"{where}: layer requires image")

    if "at" in entry and ("x" in entry or "y" in entry):
        at = entry["at"]
        if not (isinstance(at, (list, tuple)) and len(at) == 2 and at[0] == entry.get("x", at[0]) and at[1] == entry.get("y", at[1])):
            raise ValueError(f"{where}: supply x/y or at=[x, y], not conflicting offsets")
    if "at" in entry and entry["at"] is not None:
        at = entry["at"]
        if not (isinstance(at, (list, tuple)) and len(at) == 2 and all(_is_num(v) and int(v) == v for v in at)):
            raise ValueError(f"{where}: at must be two integer pixel coordinates [x, y]")
        x, y = int(at[0]), int(at[1])
    else:
        rx, ry = entry.get("x", 0), entry.get("y", 0)
        if not (_is_num(rx) and int(rx) == rx and _is_num(ry) and int(ry) == ry):
            raise ValueError(f"{where}: x and y must be integer pixel coordinates")
        x, y = int(rx), int(ry)

    z = entry.get("z", 0)
    if not _is_num(z):
        raise ValueError(f"{where}: z must be a finite number")

    blend = canonical_blend(entry.get("blend", "normal"))
    opacity = entry.get("opacity", 1.0)
    if not _is_num(opacity) or not (0.0 <= float(opacity) <= 1.0):
        raise ValueError(f"{where}: opacity must be in 0..1")
    visible = entry.get("visible", True)
    if type(visible) is not bool:
        raise ValueError(f"{where}: visible must be boolean")

    groups = _normalize_groups(entry, where)
    group_ids = entry.get("group_ids")
    if group_ids is not None and (not isinstance(group_ids, (list, tuple)) or len(group_ids) != len(groups)
                                  or not all(_is_int(value) and value > 0 for value in group_ids)):
        raise ValueError(f"{where}: group_ids needs one positive integer for each group name")
    alpha = entry.get("alpha")
    if alpha is not None and alpha not in ALPHA_MODES:
        raise ValueError(f"{where}: alpha must be one of {list(ALPHA_MODES)}")

    name = entry.get("name")
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError(f"{where}: name must be nonempty text")

    if "ops" in entry and entry["ops"] is not None:
        import transform
        transform.validate_ops(entry["ops"])

    out = {
        "image": img_ref,
        "name": name,
        "x": x,
        "y": y,
        "z": z,
        "blend": blend,
        "opacity": float(opacity),
        "visible": visible,
        "groups": groups,
        "group": groups[-1] if len(groups) == 1 else (list(groups) if groups else None),
        "_group_path": tuple(zip(groups, group_ids if group_ids is not None else [None] * len(groups))),
        **({"group_ids": list(group_ids)} if group_ids is not None else {}),
        "alpha": alpha,
        "mask": entry.get("mask"),
        "protect": entry.get("protect"),
        "ops": entry.get("ops"),
        "_source_index": index,
    }
    return out


def validate_layers(layers) -> list[dict]:
    if not isinstance(layers, (list, tuple)) or not layers:
        raise ValueError("layers must be a nonempty list of layer specs")
    normalized = [normalize_layer_spec(entry, i) for i, entry in enumerate(layers)]
    ordered = sorted(normalized, key=lambda layer: layer["z"])
    if any("group_ids" in row for row in ordered):
        for rows in (ordered, ordered[::-1]):       # a layer added without IDs joins the group it lies in or beside
            for beside, row in zip(rows, rows[1:]):
                path = list(row["_group_path"])
                for depth, (own, other) in enumerate(zip(path, beside["_group_path"])):
                    if own[0] != other[0] or own[1] not in (None, other[1]):
                        break
                    path[depth] = other
                row["_group_path"] = tuple(path)
    last = {}
    for index, row in enumerate(ordered):
        path = row["_group_path"]
        for depth, (name, group_id) in enumerate(path, 1):
            if group_id is None:
                continue
            if last.get(path[:depth], index - 1) != index - 1:
                raise ValueError(f"Cannot export group {name!r}: other layers lie between its own in layer order (group ID {group_id})")
            last[path[:depth]] = index
    return normalized


def _background_ok(bg) -> bool:
    if bg in (None, "transparent"):
        return True
    if isinstance(bg, str):
        return bool(_HEX_RE.fullmatch(bg.strip()))
    if isinstance(bg, (list, tuple)) and len(bg) in (1, 2, 3, 4):
        return all(_is_int(v) and 0 <= v <= 65535 for v in bg)
    return False


def validate_options(*, size=None, space="srgb", alpha="straight", output_alpha="straight",
                     background="transparent", bits="auto", keep_base_alpha=False):
    if size is not None:
        if not (isinstance(size, (list, tuple)) and len(size) == 2 and all(_is_int(v) and v >= 1 for v in size)):
            raise ValueError("size must be [width, height] positive integers")
    if space not in SPACES:
        raise ValueError(f"space must be one of {list(SPACES)}")
    if alpha not in ALPHA_MODES:
        raise ValueError(f"alpha must be one of {list(ALPHA_MODES)}")
    if output_alpha not in ALPHA_MODES:
        raise ValueError(f"output_alpha must be one of {list(ALPHA_MODES)}")
    if not _background_ok(background):
        raise ValueError("background must be 'transparent', #rrggbb(aa) or integer channel values")
    if bits not in ("auto", 8, 16):
        raise ValueError("bits must be 'auto', 8 or 16")
    if type(keep_base_alpha) is not bool:
        raise ValueError("keep_base_alpha must be boolean")


# ---------------------------------------------------------------- raster & mask loading (via transform)

def _as_raster(obj, *, exif: str = "apply"):
    """Convert path, Raster, PIL Image or uint8/uint16 ndarray to transform.Raster."""
    import numpy as np
    from PIL import Image
    import transform

    if isinstance(obj, transform.Raster):
        return obj
    if isinstance(obj, (str, Path)):
        return transform.load(Path(obj), exif=exif)
    if isinstance(obj, Image.Image):
        return transform.from_pil(obj, exif=exif)
    if isinstance(obj, np.ndarray):
        arr = np.ascontiguousarray(obj)
        if arr.dtype not in (np.uint8, np.uint16):
            raise ValueError(f"expected uint8 or uint16 array, got {arr.dtype}")
        if arr.ndim == 2:
            return transform.Raster(arr[..., None].copy(), "L")
        if arr.ndim == 3 and arr.shape[2] in (1, 2, 3, 4):
            mode = {1: "L", 2: "LA", 3: "RGB", 4: "RGBA"}[arr.shape[2]]
            return transform.Raster(arr.copy(), mode)
        raise ValueError(f"unsupported array shape {arr.shape}")
    raise TypeError(f"unsupported image input {type(obj).__name__}")


def _as_mask_unit(obj, expected_sizes: tuple[tuple[int, int], ...], label: str, *, exif: str = "apply"):
    """Load a mask/protect image as (float64_unit_2d, raw_u8_or_u16_2d, size, exact_one_bool_2d)."""
    import numpy as np
    from PIL import Image
    import transform

    if isinstance(obj, np.ndarray) and obj.dtype == np.bool_:
        if obj.ndim != 2:
            raise ValueError(f"{label} boolean array must be 2D")
        sz = (obj.shape[1], obj.shape[0])
        if expected_sizes and sz not in expected_sizes:
            raise ValueError(f"{label} size {list(sz)} must match {[list(s) for s in expected_sizes]}")
        u8 = np.where(obj, 255, 0).astype(np.uint8)
        return obj.astype(np.float64), u8, sz, obj.copy()

    if isinstance(obj, (str, Path)):
        r = transform.load(Path(obj), exif=exif)
    elif isinstance(obj, transform.Raster):
        r = obj
    elif isinstance(obj, Image.Image):
        r = transform.from_pil(obj, exif=exif)
    elif isinstance(obj, np.ndarray):
        arr = np.ascontiguousarray(obj)
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[..., 0]
        if arr.ndim != 2:
            raise ValueError(f"{label} array must be 2D grayscale")
        if arr.dtype.kind == "f":
            sz = (arr.shape[1], arr.shape[0])
            if expected_sizes and sz not in expected_sizes:
                raise ValueError(f"{label} size {list(sz)} must match {[list(s) for s in expected_sizes]}")
            unit = np.clip(arr.astype(np.float64), 0.0, 1.0)
            u8 = np.floor(unit * 255.0 + 0.5).astype(np.uint8)
            return unit, u8, sz, (unit >= 1.0)
        r = transform.Raster(arr[..., None].copy(), "L")
    else:
        raise TypeError(f"unsupported {label} input {type(obj).__name__}")

    if r.mode == "P":
        r = transform._expand_palette(r)
    if r.mode == "L":
        band = r.px[..., 0]
    elif r.mode == "LA":
        # Grayscale mask with alpha: multiply luma by alpha if alpha varies, else luma.
        if r.px[..., 1].min() < r.maxv and r.px[..., 0].min() == r.px[..., 0].max():
            band = r.px[..., 1]
        else:
            band = np.floor(r.px[..., 0].astype(np.float64) * r.px[..., 1].astype(np.float64) / r.maxv + 0.5).astype(r.px.dtype)
    elif r.mode == "RGBA":
        # If RGB is constant and alpha varies, use alpha? Note: standard grayscale PNG saved as RGBA has R=G=B
        # and A=255 (just like PIL convert("L")!). Always match PIL .convert("L") when A == maxv, or ITU-R 601 luma.
        rgb = r.px[..., :3].astype(np.float64)
        luma = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2])
        if r.px[..., 3].min() < r.maxv and np.ptp(rgb) == 0 and r.px[..., 0].max() > 0:
            band = r.px[..., 3]
        elif r.px[..., 3].min() < r.maxv and r.px[..., 0].max() == 0:
            band = r.px[..., 3]
        else:
            band = np.floor(luma + 0.5).astype(r.px.dtype)
    else:  # RGB
        rgb = r.px[..., :3].astype(np.float64)
        band = np.floor(0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2] + 0.5).astype(r.px.dtype)

    sz = (band.shape[1], band.shape[0])
    if expected_sizes and sz not in expected_sizes:
        raise ValueError(f"{label} size {list(sz)} must match {[list(s) for s in expected_sizes]}")
    unit = band.astype(np.float64) / float(r.maxv)
    exact_one = band == r.maxv
    return unit, band, sz, exact_one


def _raster_to_rgba(r, target_bits: int):
    """Expand any transform.Raster (L, LA, RGB, RGBA, P; 8 or 16 bit) to RGBA at target_bits (8 or 16)."""
    import numpy as np
    import transform

    base = transform._expand_palette(r) if r.mode == "P" else r
    px = base.px
    if r.mode == "P" and base.mode == "RGBA":
        px = px.copy()
        px[px[..., 3] == 0, :3] = 0
    if base.bits == 8 and target_bits == 16:
        px = px.astype(np.uint16) * 257
    elif base.bits == 16 and target_bits == 8:
        px = np.floor(px.astype(np.float64) / 257.0 + 0.5).astype(np.uint8)
    maxv = 65535 if target_bits == 16 else 255
    dt = np.uint16 if target_bits == 16 else np.uint8
    if base.mode == "RGBA":
        out = px
    elif base.mode == "RGB":
        out = np.concatenate([px, np.full(px.shape[:2] + (1,), maxv, dtype=dt)], axis=2)
    elif base.mode == "LA":
        out = np.concatenate([np.repeat(px[..., :1], 3, axis=2), px[..., 1:2]], axis=2)
    elif base.mode == "L":
        out = np.concatenate([np.repeat(px[..., :1], 3, axis=2), np.full(px.shape[:2] + (1,), maxv, dtype=dt)], axis=2)
    else:
        raise ValueError(f"unsupported raster mode {base.mode}")
    return transform.Raster(np.ascontiguousarray(out), "RGBA", info=r.info)


# ---------------------------------------------------------------- W3C blending & compositing math

def blend_separable(mode: str, cb, cs):
    """W3C Compositing and Blending Level 1 Section 10.1 separable blend functions on unit [0, 1] RGB."""
    import numpy as np

    if mode == "normal":
        return cs
    if mode == "multiply":
        return cb * cs
    if mode == "screen":
        return cb + cs - cb * cs
    if mode == "overlay":
        return np.where(cb <= 0.5, 2.0 * cb * cs, 1.0 - 2.0 * (1.0 - cb) * (1.0 - cs))
    if mode == "hard_light":
        return np.where(cs <= 0.5, 2.0 * cb * cs, 1.0 - 2.0 * (1.0 - cb) * (1.0 - cs))
    if mode == "darken":
        return np.minimum(cb, cs)
    if mode == "lighten":
        return np.maximum(cb, cs)
    if mode == "color_dodge":
        safe = np.where(cs < 1.0, 1.0 - cs, 1.0)
        dodged = np.minimum(1.0, cb / safe)
        return np.where(cb == 0.0, 0.0, np.where(cs >= 1.0, 1.0, dodged))
    if mode == "color_burn":
        safe = np.where(cs > 0.0, cs, 1.0)
        burned = 1.0 - np.minimum(1.0, (1.0 - cb) / safe)
        return np.where(cb >= 1.0, 1.0, np.where(cs <= 0.0, 0.0, burned))
    if mode == "soft_light":
        d_cb = np.where(cb <= 0.25, ((16.0 * cb - 12.0) * cb + 4.0) * cb, np.sqrt(np.maximum(cb, 0.0)))
        return np.where(
            cs <= 0.5,
            cb - (1.0 - 2.0 * cs) * cb * (1.0 - cb),
            cb + (2.0 * cs - 1.0) * (d_cb - cb),
        )
    if mode == "difference":
        return np.abs(cb - cs)
    if mode == "exclusion":
        return cb + cs - 2.0 * cb * cs
    raise ValueError(f"unknown separable blend mode {mode!r}")


def _decode_layer_working(rgba_px, maxv: int, *, space: str, alpha_mode: str):
    """Convert raw integer RGBA (H, W, 4) to working-space (straight_rgb, premult_rgb, raw_alpha) in float64."""
    import numpy as np
    from checks import colour

    f = rgba_px.astype(np.float64) / float(maxv)
    raw_c = f[..., :3]
    raw_a = f[..., 3:4]

    if alpha_mode == "straight":
        cs = colour.srgb_to_linear(raw_c, scale="unit") if space == "linear" else raw_c
        cs_pre = cs * raw_a
        return cs, cs_pre, raw_a

    # Input channels are already premultiplied in sRGB encoding.
    safe_a = np.where(raw_a > 1e-12, raw_a, 1.0)
    if space == "srgb":
        cs_pre = np.minimum(raw_c, raw_a)
        cs = np.where(raw_a > 1e-12, np.clip(raw_c / safe_a, 0.0, 1.0), 0.0)
        return cs, cs_pre, raw_a
    # space == "linear" with premultiplied sRGB input: unpremultiply, decode to linear, re-premultiply.
    cs_srgb = np.where(raw_a > 1e-12, np.clip(raw_c / safe_a, 0.0, 1.0), 0.0)
    cs_lin = colour.srgb_to_linear(cs_srgb, scale="unit")
    return cs_lin, cs_lin * raw_a, raw_a


def _encode_working_canvas(buf_pre, maxv: int, *, space: str, output_alpha: str):
    """Convert float64 premultiplied working canvas (H, W, 4) to uint8/uint16 RGBA array."""
    import numpy as np
    from checks import colour

    dt = np.uint16 if maxv == 65535 else np.uint8
    ao = np.clip(buf_pre[..., 3:4], 0.0, 1.0)
    co_pre = np.clip(buf_pre[..., :3], 0.0, 1.0)
    safe_a = np.where(ao > 1e-12, ao, 1.0)

    if output_alpha == "straight":
        co = np.where(ao > 1e-12, np.clip(co_pre / safe_a, 0.0, 1.0), 0.0)
        if space == "linear":
            co = colour.linear_to_srgb_unit(co)
        rgb_int = np.floor(np.clip(co, 0.0, 1.0) * maxv + 0.5).astype(dt)
        a_int = np.floor(ao * maxv + 0.5).astype(dt)
        rgb_int = np.where(a_int > 0, rgb_int, 0)
        return np.concatenate([rgb_int, a_int], axis=2)

    # output_alpha == "premultiplied"
    if space == "linear":
        co_lin = np.where(ao > 1e-12, np.clip(co_pre / safe_a, 0.0, 1.0), 0.0)
        co_srgb_pre = colour.linear_to_srgb_unit(co_lin) * ao
    else:
        co_srgb_pre = np.minimum(co_pre, ao)
    rgb_int = np.floor(np.clip(co_srgb_pre, 0.0, 1.0) * maxv + 0.5).astype(dt)
    a_int = np.floor(ao * maxv + 0.5).astype(dt)
    rgb_int = np.where(a_int > 0, rgb_int, 0)
    return np.concatenate([rgb_int, a_int], axis=2)


def _blend_step_in_place(dst_pre, cs, cs_pre_raw, raw_a, scale_factor, mode: str):
    """Apply one layer ROI onto dst_pre (h, w, 4) premultiplied working buffer.
    scale_factor is mask * opacity * (1 - protect) in [0, 1] (shape (h, w, 1)).
    Returns (retention_t (h, w, 1), delta_pre (h, w, 4)) for exact telescoping re-split if needed.
    """
    import numpy as np

    as_eff = raw_a * scale_factor
    cs_pre = cs_pre_raw * scale_factor

    cb_pre = dst_pre[..., :3]
    ab = dst_pre[..., 3:4]

    if mode == "add":
        # W3C Compositing-1 Section 9.1.12 Porter-Duff 'lighter' / OpenRaster 'svg:plus'
        ao = np.minimum(1.0, ab + as_eff)
        co_pre = np.minimum(1.0, cb_pre + cs_pre)
        # Backdrop retention before clamping is 1.0; if sum > 1, partition proportionally or clamp delta >= 0.
        delta_c = np.maximum(0.0, co_pre - cb_pre)
        delta_a = np.maximum(0.0, ao - ab)
        t = np.ones_like(as_eff)
        out_pre = np.concatenate([co_pre, ao], axis=2)
        delta_pre = np.concatenate([delta_c, delta_a], axis=2)
        dst_pre[:] = out_pre
        return t, delta_pre

    t = 1.0 - as_eff
    ao = as_eff + ab * t
    if mode == "normal":
        delta_c = cs_pre
        co_pre = cs_pre + cb_pre * t
    else:
        safe_ab = np.where(ab > 1e-12, ab, 1.0)
        cb = np.where(ab > 1e-12, np.clip(cb_pre / safe_ab, 0.0, 1.0), 0.0)
        blended = blend_separable(mode, cb, cs)
        delta_c = (1.0 - ab) * cs_pre + ab * as_eff * blended
        co_pre = cb_pre * t + delta_c

    dst_pre[..., :3] = co_pre
    dst_pre[..., 3:4] = ao
    delta_pre = np.concatenate([delta_c, as_eff], axis=2)
    return t, delta_pre


# ---------------------------------------------------------------- canvas & stack execution

def _build_initial_canvas(size: tuple[int, int], target_bits: int, *, base=None, background="transparent",
                          exif: str = "apply"):
    """Build initial integer RGBA transform.Raster of (W, H) at target_bits."""
    import transform

    W, H = size
    maxv = 65535 if target_bits == 16 else 255
    dt = "uint16" if target_bits == 16 else "uint8"
    import numpy as np

    seed = transform.Raster(np.zeros((1, 1, 4), dtype=getattr(np, dt)), "RGBA")
    notes = []
    _, cv = transform.canvas_of(seed, (W, H), background, notes)
    if base is not None:
        base_r = _raster_to_rgba(_as_raster(base, exif=exif), target_bits)
        if base_r.size != (W, H):
            base_r = transform.window(base_r, [0, 0, W, H], fill="transparent")
        if background in (None, "transparent"):
            cv = base_r
        else:
            # Composite base over explicit background in sRGB straight alpha.
            buf = np.zeros((H, W, 4), dtype=np.float64)
            _, c0_pre, a0 = _decode_layer_working(cv.px, maxv, space="srgb", alpha_mode="straight")
            buf[..., :3], buf[..., 3:4] = c0_pre, a0
            cs, cs_pre, as_ = _decode_layer_working(base_r.px, maxv, space="srgb", alpha_mode="straight")
            _blend_step_in_place(buf, cs, cs_pre, as_, np.ones((H, W, 1), dtype=np.float64), "normal")
            cv = transform.Raster(_encode_working_canvas(buf, maxv, space="srgb", output_alpha="straight"),
                                  "RGBA", info=base_r.info)
    return cv


def _prepare_loaded_layers(layers, *, size=None, base=None, space="srgb", alpha="straight",
                           bits="auto", resolve=None, exif="apply"):
    """Normalize, load, apply optional per-layer transform ops, determine canvas size & bit depth, and sort by (z, index)."""
    import transform

    specs = validate_layers(layers)
    get = resolve or (lambda p: Path(p) if isinstance(p, (str, Path)) else p)

    loaded = []
    base_raster = _as_raster(get(base) if isinstance(base, (str, Path)) else base, exif=exif) if base is not None else None

    for spec in specs:
        src = spec["image"]
        input_label = str(src) if isinstance(src, (str, Path)) else None
        r = _as_raster(get(src) if isinstance(src, (str, Path)) else src, exif=exif)

        mask_obj = spec.get("mask")
        mask_label = str(mask_obj) if isinstance(mask_obj, (str, Path)) else None
        mask_r = None
        if mask_obj is not None:
            m_src = get(mask_obj) if isinstance(mask_obj, (str, Path)) else mask_obj
            m_unit, m_band, m_sz, _ = _as_mask_unit(m_src, (r.size,), f"layers[{spec['_source_index']}].mask", exif=exif)
            mask_r = transform.Raster(m_band[..., None].copy(), "L")

        if spec.get("ops"):
            # Delegate any placement/scale/pad/crop ops to transform.apply!
            r, mask_r, op_rec = transform.apply(r, spec["ops"], mask=mask_r)
        else:
            op_rec = None

        stem = Path(input_label).stem if input_label else f"{spec['_source_index'] + 1:02d}"
        loaded.append({
            **spec,
            "name": spec["name"] or stem,
            "input_path": input_label,
            "mask_path": mask_label,
            "raster": r,
            "mask_raster": mask_r,
            "transform_record": op_rec,
        })

    if size is not None:
        W, H = int(size[0]), int(size[1])
    elif base_raster is not None:
        W, H = base_raster.size
    else:
        W, H = loaded[0]["raster"].size

    if bits == "auto":
        any_16 = (base_raster is not None and base_raster.bits == 16) or any(row["raster"].bits == 16 for row in loaded)
        target_bits = 16 if any_16 else 8
    else:
        target_bits = int(bits)

    # Stable sort by (z, original_index) for deterministic back-to-front stacking.
    ordered = sorted(loaded, key=lambda row: (row["z"], row["_source_index"]))
    for idx, row in enumerate(ordered):
        row["index"] = idx
    return ordered, (W, H), target_bits, base_raster


def compose_layers(
    layers,
    *,
    size=None,
    base=None,
    background="transparent",
    protect=None,
    space: str = "srgb",
    alpha: str = "straight",
    output_alpha: str = "straight",
    bits="auto",
    keep_base_alpha: bool = False,
    keep_palette: bool = False,
    track_contributions: bool = False,
    resolve=None,
    exif: str = "apply",
):
    """Stack layers onto a canvas in float64 W3C compositing & blending arithmetic.

    Returns (composite_raster, layout_doc, state) where state holds ordered loaded layers and
    (when track_contributions=True) exact per-layer premultiplied visible contributions.
    """
    import numpy as np
    import transform

    validate_options(size=size, space=space, alpha=alpha, output_alpha=output_alpha,
                     background=background, bits=bits, keep_base_alpha=keep_base_alpha)
    get = resolve or (lambda p: Path(p) if isinstance(p, (str, Path)) else p)

    ordered, (W, H), target_bits, base_raw = _prepare_loaded_layers(
        layers, size=size, base=base, space=space, alpha=alpha, bits=bits, resolve=get, exif=exif
    )
    maxv = 65535 if target_bits == 16 else 255

    initial_cv = _build_initial_canvas((W, H), target_bits, base=base_raw, background=background, exif=exif)
    saved_base_alpha = initial_cv.px[..., 3].copy() if keep_base_alpha else None

    cv_for_blend = initial_cv
    if keep_base_alpha:
        opaque_px = initial_cv.px.copy()
        opaque_px[..., 3] = maxv
        cv_for_blend = transform.Raster(opaque_px, "RGBA", info=initial_cv.info)

    canvas_prot_unit = None
    canvas_prot_exact = None
    protect_label = str(protect) if isinstance(protect, (str, Path)) else None
    if protect is not None:
        p_src = get(protect) if isinstance(protect, (str, Path)) else protect
        canvas_prot_unit, _, _, canvas_prot_exact = _as_mask_unit(p_src, ((W, H),), "protect", exif=exif)

    # Pre-compute clipping metadata & active union bounding box [ux0, uy0, ux1, uy1].
    ux0, uy0, ux1, uy1 = W, H, 0, 0
    for row in ordered:
        lw, lh = row["raster"].size
        x, y = row["x"], row["y"]
        cx0, cy0 = max(0, x), max(0, y)
        cx1, cy1 = min(W, x + lw), min(H, y + lh)
        clipped = (cx0 != x) or (cy0 != y) or (cx1 != x + lw) or (cy1 != y + lh)
        off_canvas = (cx1 <= cx0) or (cy1 <= cy0)
        row["clipped"] = bool(clipped)
        row["off_canvas"] = bool(off_canvas)
        row["clipped_box"] = None if off_canvas else [int(cx0), int(cy0), int(cx1), int(cy1)]
        if row["visible"] and row["opacity"] > 0.0 and not off_canvas:
            ux0, uy0 = min(ux0, cx0), min(uy0, cy0)
            ux1, uy1 = max(ux1, cx1), max(uy1, cy1)

    if track_contributions or output_alpha != "straight":
        ux0, uy0, ux1, uy1 = 0, 0, W, H

    has_active_roi = (ux1 > ux0) and (uy1 > uy0)
    uW = (ux1 - ux0) if has_active_roi else 0
    uH = (uy1 - uy0) if has_active_roi else 0

    # Working premultiplied float64 accumulator over active ROI (uH, uW, 4) — huge speedup on large canvases!
    if has_active_roi:
        root_buf = np.zeros((uH, uW, 4), dtype=np.float64)
        _, init_pre, init_a = _decode_layer_working(
            cv_for_blend.px[uy0:uy1, ux0:ux1], maxv, space=space, alpha_mode="straight"
        )
        root_buf[..., :3] = init_pre
        root_buf[..., 3:4] = init_a
        touched = np.zeros((uH, uW), dtype=np.bool_)
    else:
        root_buf = np.zeros((0, 0, 4), dtype=np.float64)
        touched = np.zeros((0, 0), dtype=np.bool_)

    # If tracking contributions, ux0=0, uy0=0, uW=W, uH=H.
    base_contrib = root_buf.copy() if track_contributions else None
    layer_contribs = [np.zeros((H, W, 4), dtype=np.float64) for _ in ordered] if track_contributions else None

    def _attenuate_contribs(indices, roi_y, roi_x, t_roi):
        if not track_contributions:
            return
        for idx in indices:
            if idx == -1:
                base_contrib[roi_y, roi_x] *= t_roi
            else:
                layer_contribs[idx][roi_y, roi_x] *= t_roi

    def _process_group(depth: int, start: int, parent_buf, prior_indices: list[int]):
        """Composite consecutive layers with the same group ancestry on an isolated buffer."""
        if depth == 0:
            buf = parent_buf
            group_indices = prior_indices  # includes -1 for base
        else:
            buf = np.zeros((uH, uW, 4), dtype=np.float64)
            group_indices = []

        g_x0, g_y0, g_x1, g_y1 = uW, uH, 0, 0
        idx = start
        prefix = ordered[start]["_group_path"][:depth]

        while idx < len(ordered):
            row = ordered[idx]
            path = row["_group_path"]
            if path[:depth] != prefix:
                break
            if len(path) > depth:
                child_box, child_indices, idx = _process_group(depth + 1, idx, buf, group_indices)
                if child_box is not None:
                    g_x0, g_y0 = min(g_x0, child_box[0]), min(g_y0, child_box[1])
                    g_x1, g_y1 = max(g_x1, child_box[2]), max(g_y1, child_box[3])
                group_indices.extend(child_indices)
                continue

            r = row["raster"]
            lw, lh = r.size
            x, y = row["x"], row["y"]
            off_canvas = row["off_canvas"]

            # Validate per-layer protect even if hidden/off-canvas so invalid shapes raise consistently.
            l_prot_unit = None
            l_prot_size = None
            if row.get("protect") is not None:
                lp_src = get(row["protect"]) if isinstance(row["protect"], (str, Path)) else row["protect"]
                allowed_lp = ((lw, lh),) if (lw, lh) == (W, H) else ((lw, lh), (W, H))
                l_prot_unit, l_prot_band, l_prot_size, _ = _as_mask_unit(
                    lp_src, allowed_lp, f"layers[{row['_source_index']}].protect", exif=exif
                )
                row["protect_raster"] = transform.Raster(np.ascontiguousarray(l_prot_band[..., None]), "L")

            if has_active_roi and row["visible"] and row["opacity"] > 0.0 and not off_canvas:
                cx0, cy0, cx1, cy1 = row["clipped_box"]
                rcx0, rcy0 = cx0 - ux0, cy0 - uy0
                rcx1, rcy1 = cx1 - ux0, cy1 - uy0
                # Use transform.window for exact placement/clipping of the layer and its mask!
                sub_box = [cx0 - x, cy0 - y, cx1 - x, cy1 - y]
                rgba_r = _raster_to_rgba(r, target_bits)
                piece = transform.window(rgba_r, sub_box, fill="transparent")

                scale_roi = np.full((cy1 - cy0, cx1 - cx0, 1), float(row["opacity"]), dtype=np.float64)
                if row["mask_raster"] is not None:
                    m_piece = transform.window(row["mask_raster"], sub_box, fill=[0])
                    m_unit = m_piece.px[..., :1].astype(np.float64) / float(m_piece.maxv)
                    scale_roi = scale_roi * m_unit

                if l_prot_unit is not None:
                    if l_prot_size == (lw, lh):
                        lp_roi = l_prot_unit[cy0 - y:cy1 - y, cx0 - x:cx1 - x, None]
                    else:
                        lp_roi = l_prot_unit[cy0:cy1, cx0:cx1, None]
                    scale_roi = scale_roi * (1.0 - lp_roi)

                if canvas_prot_unit is not None:
                    cp_roi = canvas_prot_unit[cy0:cy1, cx0:cx1, None]
                    scale_roi = scale_roi * (1.0 - cp_roi)

                layer_alpha_mode = row["alpha"] or alpha
                cs, cs_pre_raw, raw_a = _decode_layer_working(
                    piece.px, maxv, space=space, alpha_mode=layer_alpha_mode
                )
                active = (raw_a[..., 0] * scale_roi[..., 0]) > 0.0
                if np.any(active):
                    touched[rcy0:rcy1, rcx0:rcx1] |= active
                    roi_y = slice(rcy0, rcy1)
                    roi_x = slice(rcx0, rcx1)
                    t_roi, delta_pre = _blend_step_in_place(
                        buf[roi_y, roi_x], cs, cs_pre_raw, raw_a, scale_roi, row["blend"]
                    )
                    if track_contributions:
                        _attenuate_contribs(group_indices, roi_y, roi_x, t_roi)
                        layer_contribs[row["index"]][roi_y, roi_x] = delta_pre
                    g_x0, g_y0 = min(g_x0, rcx0), min(g_y0, rcy0)
                    g_x1, g_y1 = max(g_x1, rcx1), max(g_y1, rcy1)

            group_indices.append(row["index"])
            idx += 1

        g_box = [g_x0, g_y0, g_x1, g_y1] if (g_x1 > g_x0 and g_y1 > g_y0) else None
        if depth > 0 and g_box is not None:
            # Isolated group composites onto parent stack with normal (src-over), opacity 1.0.
            ry, rx = slice(g_box[1], g_box[3]), slice(g_box[0], g_box[2])
            g_roi = buf[ry, rx]
            g_a = g_roi[..., 3:4]
            t_parent = 1.0 - g_a
            parent_buf[ry, rx, :3] = g_roi[..., :3] + parent_buf[ry, rx, :3] * t_parent
            parent_buf[ry, rx, 3:4] = g_a + parent_buf[ry, rx, 3:4] * t_parent
            if track_contributions:
                _attenuate_contribs(prior_indices, ry, rx, t_parent)
        return g_box, group_indices, idx

    prior = [-1]
    pos = 0
    while pos < len(ordered):
        _, _, pos = _process_group(0, pos, root_buf, prior)

    if not has_active_roi:
        out_px = initial_cv.px.copy()
    elif (ux0, uy0, ux1, uy1) == (0, 0, W, H):
        out_px = _encode_working_canvas(root_buf, maxv, space=space, output_alpha=output_alpha)
        if output_alpha == "straight" and not np.all(touched):
            untouched = ~touched
            out_px[untouched] = initial_cv.px[untouched]
    else:
        out_px = initial_cv.px.copy()
        sub_out = _encode_working_canvas(root_buf, maxv, space=space, output_alpha=output_alpha)
        if not np.all(touched):
            untouched = ~touched
            sub_out[untouched] = initial_cv.px[uy0:uy1, ux0:ux1][untouched]
        out_px[uy0:uy1, ux0:ux1] = sub_out

    if keep_base_alpha and saved_base_alpha is not None:
        out_px[..., 3] = saved_base_alpha
        if output_alpha == "straight":
            # Do NOT zero RGB where base alpha == 0 if source itself had RGB? Wait: pixel_edits.finish does
            # result.putalpha(source.getchannel("A")) AFTER Image.composite, keeping source RGB under A=0 if untouched!
            pass

    # Enforce byte-exact preservation on protected pixels (protect == maxv).
    protected_count = 0
    protected_changed = 0
    if canvas_prot_exact is not None:
        protected_count = int(np.count_nonzero(canvas_prot_exact))
        if protected_count:
            out_px[canvas_prot_exact] = initial_cv.px[canvas_prot_exact]
            protected_changed = int(np.count_nonzero(np.any(out_px[canvas_prot_exact] != initial_cv.px[canvas_prot_exact], axis=-1)))

    out_raster = transform.Raster(out_px, "RGBA", info=initial_cv.info)
    notes = []
    if keep_palette:
        pal_sources = [row["raster"] for row in ordered if row["raster"].mode == "P"]
        if pal_sources:
            p0 = pal_sources[0]
            out_raster = _try_keep_palette(out_raster, p0, notes)

    layout_layers = []
    for row in ordered:
        entry = {
            "index": row["index"],
            "source_index": row["_source_index"],
            "name": row["name"],
            "input": row["input_path"] or f"layers/{row['index'] + 1:02d}.png",
            "size": list(row["raster"].size),
            "x": row["x"],
            "y": row["y"],
            "at": [row["x"], row["y"]],
            "z": row["z"],
            "blend": row["blend"],
            "composite_op": ORA_OPS[row["blend"]],
            "opacity": row["opacity"],
            "visible": row["visible"],
            "alpha": row["alpha"] or alpha,
            "groups": list(row["groups"]),
            "clipped": row["clipped"],
            "off_canvas": row["off_canvas"],
            "clipped_box": row["clipped_box"],
        }
        if row["groups"]:
            entry["group"] = row["groups"][0] if len(row["groups"]) == 1 else list(row["groups"])
        if "group_ids" in row:
            entry["group_ids"] = row["group_ids"]
        if row["mask_path"] or row["mask_raster"] is not None:
            entry["mask"] = row["mask_path"] or f"layers/{row['index'] + 1:02d}-mask.png"
        if row.get("protect") is not None:
            entry["protect"] = str(row["protect"]) if isinstance(row["protect"], (str, Path)) else True
        layout_layers.append(entry)

    layout_doc = {
        "schema": SCHEMA,
        "size": [W, H],
        "space": space,
        "alpha": alpha,
        "output_alpha": output_alpha,
        "bits": target_bits,
        "background": background,
        "keep_base_alpha": keep_base_alpha,
        "protected_pixels": protected_count,
        "protected_changed": protected_changed,
        "output": out_raster.facts(),
        "layers": layout_layers,
    }
    if base is not None and isinstance(base, (str, Path)):
        layout_doc["base"] = str(base)
    if protect_label is not None:
        layout_doc["protect"] = protect_label
    if notes:
        layout_doc["notes"] = notes

    state = {
        "ordered": ordered,
        "has_base": base_raw is not None,
        "initial_canvas": initial_cv,
        "protect_exact": canvas_prot_exact,
        "protect_unit": canvas_prot_unit,
        "working_canvas": root_buf,
        "base_contribution": base_contrib,
        "layer_contributions": layer_contribs,
    }
    return out_raster, layout_doc, state


def _try_keep_palette(rgba_r, ref_p, notes: list[str]):
    """Keep mode P when all output RGBA colours appear in ref_p's palette + transparency table."""
    import numpy as np
    import transform

    if rgba_r.bits != 8:
        notes.append("palette expanded to 16-bit RGBA")
        return rgba_r
    pal = np.array((ref_p.palette + [0] * 768)[:768], np.uint8).reshape(256, 3)
    alpha = np.full(256, 255, np.uint8)
    if isinstance(ref_p.transparency, int):
        alpha[ref_p.transparency] = 0
    elif isinstance(ref_p.transparency, list):
        alpha[:len(ref_p.transparency)] = ref_p.transparency
    n_entries = max(1, len(ref_p.palette) // 3)
    table = np.column_stack([pal[:n_entries], alpha[:n_entries]])
    lookup = {}
    for idx in range(n_entries):
        rgba_t = tuple(int(v) for v in table[idx])
        key = (0, 0, 0, 0) if rgba_t[3] == 0 else rgba_t
        lookup.setdefault(key, idx)

    flat = rgba_r.px.reshape(-1, 4).copy()
    flat[flat[:, 3] == 0, :3] = 0
    uniq, inv = np.unique(flat, axis=0, return_inverse=True)
    mapped = []
    for row in uniq:
        key = tuple(int(v) for v in row)
        if key not in lookup:
            notes.append("palette expanded to RGBA: compositing created colours outside the input palette")
            return rgba_r
        mapped.append(lookup[key])
    idx_px = np.array(mapped, dtype=np.uint8)[inv].reshape(rgba_r.px.shape[0], rgba_r.px.shape[1], 1)
    return transform.Raster(idx_px, "P", palette=list(ref_p.palette), transparency=ref_p.transparency, info=rgba_r.info)


# ---------------------------------------------------------------- re-split (per-layer visible contributions)

def re_split(
    layout_or_layers,
    *,
    size=None,
    base=None,
    background="transparent",
    protect=None,
    space=None,
    alpha=None,
    bits=None,
    resolve=None,
    exif: str = "apply",
) -> dict:
    """Given a layout (layout.json path/dict, .ora path, or layer list), compute each layer's visible
    contribution on the final canvas.

    Returns {
      "composite": transform.Raster,
      "layout": layout_doc,
      "reconstruction_max_diff": int,
      "base": {"premultiplied": ndarray, "visible_rgba": Raster, "visible_pixels": int},
      "layers": [
        {
          "index": i,
          "name": str,
          "visible_rgba": transform.Raster (straight RGBA of canvas size W x H),
          "layer_crop_rgba": transform.Raster (straight RGBA cropped back to the layer's w x h),
          "visible_mask": transform.Raster (L mask of effective visible alpha on canvas),
          "premultiplied": np.ndarray (H, W, 4) float64 in working space,
          "visible_pixels": int,
          "occluded_pixels": int,
          "clipped_pixels": int,
          "visible_share": float,
        }, ...
      ],
    }
    """
    import numpy as np
    import transform

    temp_dir = None
    try:
        if isinstance(layout_or_layers, (str, Path)):
            p = Path(layout_or_layers)
            if p.suffix.lower() == ".ora":
                import tempfile
                temp_dir = tempfile.TemporaryDirectory()
                td = Path(temp_dir.name)
                unpack_ora(p, td)
                doc = json.loads((td / "layout.json").read_text(encoding="utf-8"))
                base_dir = td
                get = lambda ref: (base_dir / ref) if isinstance(ref, (str, Path)) and not Path(ref).is_absolute() else Path(ref)
            else:
                doc = json.loads(p.read_text(encoding="utf-8-sig"))
                base_dir = p.parent
                get = resolve or (lambda ref: (base_dir / ref) if isinstance(ref, (str, Path)) and not Path(ref).is_absolute() else Path(ref))
            layers = doc["layers"]
            size = size or doc.get("size")
            space = space or doc.get("space", "srgb")
            alpha = alpha or doc.get("alpha", "straight")
            bits = bits or doc.get("bits", "auto")
            background = doc.get("background", background)
            if base is None and doc.get("base"):
                base = doc["base"]
            if protect is None and doc.get("protect"):
                protect = doc["protect"]
        elif isinstance(layout_or_layers, dict) and "layers" in layout_or_layers:
            doc = layout_or_layers
            layers = doc["layers"]
            size = size or doc.get("size")
            space = space or doc.get("space", "srgb")
            alpha = alpha or doc.get("alpha", "straight")
            bits = bits or doc.get("bits", "auto")
            background = doc.get("background", background)
            if base is None and doc.get("base"):
                base = doc["base"]
            if protect is None and doc.get("protect"):
                protect = doc["protect"]
            get = resolve
        else:
            layers = layout_or_layers
            space = space or "srgb"
            alpha = alpha or "straight"
            bits = bits or "auto"
            get = resolve

        comp_r, layout_doc, state = compose_layers(
            layers,
            size=size,
            base=base,
            background=background,
            protect=protect,
            space=space,
            alpha=alpha,
            output_alpha="straight",
            bits=bits,
            track_contributions=True,
            resolve=get,
            exif=exif,
        )
        W, H = layout_doc["size"]
        target_bits = layout_doc["bits"]
        maxv = 65535 if target_bits == 16 else 255
        dt = np.uint16 if target_bits == 16 else np.uint8

        base_pre = state["base_contribution"]
        layer_pres = state["layer_contributions"]
        ordered = state["ordered"]

        # Exact telescoping sum check: base_pre + sum(layer_pres) == working_canvas
        summed_pre = base_pre.copy()
        for lp in layer_pres:
            summed_pre = summed_pre + lp
        recon_px = _encode_working_canvas(summed_pre, maxv, space=space, output_alpha="straight")
        if layout_doc["protected_pixels"] and protect is not None:
            p_src = (get or (lambda x: x))(protect) if isinstance(protect, (str, Path)) else protect
            _, _, _, c_exact = _as_mask_unit(p_src, ((W, H),), "protect", exif=exif)
            recon_px[c_exact] = state["initial_canvas"].px[c_exact]
        recon_diff = int(np.max(np.abs(comp_r.px.astype(np.int64) - recon_px.astype(np.int64))))

        base_rgba_px = _encode_working_canvas(base_pre, maxv, space=space, output_alpha="straight")
        base_info = {
            "premultiplied": base_pre,
            "visible_rgba": transform.Raster(base_rgba_px, "RGBA"),
            "visible_pixels": int(np.count_nonzero(base_rgba_px[..., 3] > 0)),
        }

        results = []
        for row, l_pre in zip(ordered, layer_pres):
            vis_rgba_px = _encode_working_canvas(l_pre, maxv, space=space, output_alpha="straight")
            vis_raster = transform.Raster(vis_rgba_px, "RGBA")
            vis_mask = transform.Raster(vis_rgba_px[..., 3:4].copy(), "L")

            # Map back to layer-local [0..lw, 0..lh] coordinates via transform.window!
            lw, lh = row["raster"].size
            x, y = row["x"], row["y"]
            crop_r = transform.window(vis_raster, [x, y, x + lw, y + lh], fill="transparent")

            # Compute source active pixels vs clipped vs occluded counts.
            src_rgba = _raster_to_rgba(row["raster"], target_bits)
            src_a = src_rgba.px[..., 3].astype(np.float64) / maxv
            if row["mask_raster"] is not None:
                src_a = src_a * (row["mask_raster"].px[..., 0].astype(np.float64) / float(row["mask_raster"].maxv))
            src_a = src_a * (row["opacity"] if row["visible"] else 0.0)
            src_active = src_a > (0.5 / maxv)
            total_active = int(np.count_nonzero(src_active))

            cx0, cy0 = max(0, x), max(0, y)
            cx1, cy1 = min(W, x + lw), min(H, y + lh)
            if cx1 > cx0 and cy1 > cy0:
                on_canvas_active = int(np.count_nonzero(src_active[cy0 - y:cy1 - y, cx0 - x:cx1 - x]))
            else:
                on_canvas_active = 0
            clipped_px = max(0, total_active - on_canvas_active)
            vis_px = int(np.count_nonzero(vis_rgba_px[..., 3] > 0))
            occluded_px = max(0, on_canvas_active - vis_px)

            results.append({
                "index": row["index"],
                "source_index": row["_source_index"],
                "name": row["name"],
                "x": x,
                "y": y,
                "z": row["z"],
                "blend": row["blend"],
                "visible_rgba": vis_raster,
                "layer_crop_rgba": crop_r,
                "visible_mask": vis_mask,
                "premultiplied": l_pre,
                "visible_pixels": vis_px,
                "occluded_pixels": occluded_px,
                "clipped_pixels": clipped_px,
                "visible_share": round(vis_px / total_active, 6) if total_active else 0.0,
            })

        return {
            "composite": comp_r,
            "layout": layout_doc,
            "reconstruction_max_diff": recon_diff,
            "base": base_info,
            "layers": results,
        }
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


# ---------------------------------------------------------------- OpenRaster (.ora) pack & unpack

def _encode_png_bytes(raster, *, compress_level: int = 6) -> bytes:
    """Lossless PNG bytes for 8-bit or 16-bit transform.Raster (including mode P)."""
    import numpy as np
    import transform

    if raster.bits == 16 and raster.mode != "L":
        import cv2
        a = raster.px
        if raster.mode == "LA":
            a = np.stack([a[..., 0], a[..., 0], a[..., 0], a[..., 1]], -1)
        a = a[..., [2, 1, 0, 3]] if a.shape[2] == 4 else a[..., ::-1]
        ok, buf = cv2.imencode(".png", np.ascontiguousarray(a), [cv2.IMWRITE_PNG_COMPRESSION, compress_level])
        if not ok:
            raise ValueError("failed to encode 16-bit PNG")
        return buf.tobytes()

    im = transform.to_pil(raster)
    kw = {"compress_level": compress_level}
    if raster.info.get("icc_profile"):
        kw["icc_profile"] = raster.info["icc_profile"]
    if raster.mode == "P" and raster.transparency is not None:
        kw["transparency"] = bytes(raster.transparency) if isinstance(raster.transparency, list) else raster.transparency
    bio = io.BytesIO()
    im.save(bio, format="PNG", **kw)
    return bio.getvalue()


def _decode_png_bytes(blob: bytes):
    """Decode 8-bit or 16-bit PNG bytes into a transform.Raster preserving bit depth and palette."""
    import numpy as np
    from PIL import Image
    import transform

    if blob[:8] == b"\x89PNG\r\n\x1a\n" and blob[12:16] == b"IHDR":
        depth, ctype = blob[24], blob[25]
        if depth == 16 and ctype in (2, 4, 6):
            import cv2
            arr = cv2.imdecode(np.frombuffer(blob, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if arr is None:
                raise ValueError("cannot decode 16-bit PNG stream")
            if arr.ndim == 2:
                arr = arr[..., None]
            if ctype == 4 and arr.shape[2] == 4:
                arr = np.stack([arr[..., 0], arr[..., 3]], -1)
                mode = "LA"
            else:
                arr = arr[..., [2, 1, 0, 3]] if arr.shape[2] == 4 else arr[..., ::-1]
                mode = "RGBA" if arr.shape[2] == 4 else "RGB"
            return transform.Raster(np.ascontiguousarray(arr), mode)
    with Image.open(io.BytesIO(blob)) as im:
        im.load()
        return transform.from_pil(im, exif="apply")


def masked_raster(raw_rgba, mask_l):
    """Apply grayscale mask to an RGBA transform.Raster's alpha channel for external ORA editors."""
    import numpy as np

    if raw_rgba.size != mask_l.size:
        raise ValueError("Layer mask must match its raster")
    out = raw_rgba.copy()
    a = out.px[..., 3].astype(np.float64)
    m = mask_l.px[..., 0].astype(np.float64) / float(mask_l.maxv)
    out.px[..., 3] = np.floor(a * m + 0.5).astype(out.px.dtype)
    return out


def pack_ora(
    ora_path: Path,
    composite_raster,
    layout_doc: dict,
    state: dict,
    *,
    artwork_name: str = "Artwork",
    composite_bytes: bytes | None = None,
    compress_level: int = 6,
) -> Path:
    """Write an OpenRaster 0.0.3 .ora archive from a composed stack."""
    from PIL import Image
    import transform

    W, H = layout_doc["size"]
    target_bits = layout_doc["bits"]
    ordered = state["ordered"]

    root = ET.Element("image", w=str(W), h=str(H), version="0.0.3", name=str(artwork_name))
    if layout_doc.get("space", "srgb") != "srgb":
        root.set(EXT + "space", layout_doc["space"])
    if layout_doc.get("alpha", "straight") != "straight":
        root.set(EXT + "alpha", layout_doc["alpha"])
    if layout_doc.get("output_alpha", "straight") != "straight":
        root.set(EXT + "output_alpha", layout_doc["output_alpha"])
    if layout_doc.get("background", "transparent") not in (None, "transparent"):
        root.set(EXT + "background", json.dumps(layout_doc["background"]))
    if layout_doc.get("keep_base_alpha"):
        root.set(EXT + "keep_base_alpha", "true")
    stack_el = ET.SubElement(root, "stack")

    with zipfile.ZipFile(ora_path, "w", compression=zipfile.ZIP_STORED) as archive:
        # OpenRaster spec: mimetype MUST be the first member, uncompressed.
        archive.writestr("mimetype", b"image/openraster")

        if state.get("protect_unit") is not None:
            import numpy as np
            import transform
            p_u8 = np.floor(np.clip(state["protect_unit"], 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
            p_r = transform.Raster(p_u8[..., None], "L")
            root.set(EXT + "protect", "data/00-protect.png")
            archive.writestr("data/00-protect.png", _encode_png_bytes(p_r, compress_level=compress_level))

        if state.get("has_base"):
            base_cv = state["initial_canvas"]
            base_node = ET.Element(
                "layer",
                name="base",
                src="data/00-base.png",
                x="0",
                y="0",
                opacity="1.0",
                visibility="visible",
                **{"composite-op": ORA_OPS["normal"]},
            )
            base_node.set(EXT + "base", "true")
            archive.writestr("data/00-base.png", _encode_png_bytes(base_cv, compress_level=compress_level))
            stack_el.insert(0, base_node)

        def _write_group(parent_el, depth: int, start: int) -> int:
            idx = start
            prefix = ordered[start]["_group_path"][:depth]
            while idx < len(ordered):
                row = ordered[idx]
                path = row["_group_path"]
                if path[:depth] != prefix:
                    break
                if len(path) > depth:
                    child_el = ET.Element("stack", name=path[depth][0], isolation="isolate")
                    parent_el.insert(0, child_el)
                    idx = _write_group(child_el, depth + 1, idx)
                    continue

                stem = f"data/{row['index'] + 1:02d}"
                attrs = {
                    "name": str(row["name"]),
                    "src": stem + ".png",
                    "x": str(row["x"]),
                    "y": str(row["y"]),
                    "opacity": str(row["opacity"]),
                    "visibility": "visible" if row["visible"] else "hidden",
                    "composite-op": ORA_OPS[row["blend"]],
                }
                node = ET.Element("layer", **attrs)
                if row["z"] != 0:
                    node.set(EXT + "z", str(row["z"]))
                if row["alpha"] is not None:
                    node.set(EXT + "alpha", row["alpha"])
                if row.get("protect_raster") is not None:
                    member = stem + "-protect.png"
                    node.set(EXT + "protect", member)
                    archive.writestr(member, _encode_png_bytes(row["protect_raster"], compress_level=compress_level))

                raw_r = row["raster"]
                rgba_r = _raster_to_rgba(raw_r, raw_r.bits)
                if raw_r.mode != "RGBA":
                    node.set(EXT + "source", stem + "-source.png")
                    archive.writestr(stem + "-source.png", _encode_png_bytes(raw_r, compress_level=compress_level))

                if row["mask_raster"] is not None:
                    m_r = row["mask_raster"]
                    node.set(EXT + "mask", stem + "-mask.png")
                    node.set(EXT + "raw", stem + "-raw.png")
                    archive.writestr(stem + "-mask.png", _encode_png_bytes(m_r, compress_level=compress_level))
                    archive.writestr(stem + "-raw.png", _encode_png_bytes(rgba_r, compress_level=compress_level))
                    shown_r = masked_raster(rgba_r, m_r)
                else:
                    shown_r = rgba_r

                archive.writestr(stem + ".png", _encode_png_bytes(shown_r, compress_level=compress_level))
                parent_el.insert(0, node)
                idx += 1
            return idx

        pos = 0
        while pos < len(ordered):
            pos = _write_group(stack_el, 0, pos)

        archive.writestr("stack.xml", ET.tostring(root, encoding="utf-8", xml_declaration=True))
        merged_png = composite_bytes if composite_bytes is not None else _encode_png_bytes(composite_raster, compress_level=compress_level)
        archive.writestr("mergedimage.png", merged_png)

        # OpenRaster thumbnail (<= 256x256 8-bit RGBA).
        thumb_8 = _raster_to_rgba(composite_raster, 8) if target_bits == 16 else _raster_to_rgba(composite_raster, 8)
        thumb_im = transform.to_pil(thumb_8)
        thumb_im.thumbnail((256, 256), Image.Resampling.LANCZOS)
        t_bio = io.BytesIO()
        thumb_im.save(t_bio, format="PNG", compress_level=compress_level)
        archive.writestr("Thumbnails/thumbnail.png", t_bio.getvalue())

    return ora_path


def unpack_ora(source: Path, dest: Path, *, keep_source_modes: bool = False) -> Path:
    """Unpack an OpenRaster .ora archive into dest/layers/, dest/layout.json, dest/composite.png and dest/roundtrip.json."""
    import numpy as np
    import transform

    source = Path(source)
    dest = Path(dest)
    with zipfile.ZipFile(source) as archive:
        if "mimetype" not in archive.namelist() or archive.read("mimetype") != b"image/openraster":
            raise ValueError("expected an OpenRaster .ora file")
        root = ET.fromstring(archive.read("stack.xml"))
        w = int(root.get("w", 0))
        h = int(root.get("h", 0))
        if w < 1 or h < 1:
            raise ValueError("OpenRaster canvas dimensions must be positive integers")
        size = [w, h]
        space = root.get(EXT + "space", "srgb")
        alpha = root.get(EXT + "alpha", "straight")
        output_alpha = root.get(EXT + "output_alpha", "straight")
        bg_attr = root.get(EXT + "background")
        background = json.loads(bg_attr) if bg_attr else "transparent"
        keep_base_alpha = root.get(EXT + "keep_base_alpha") == "true"
        prot_member = root.get(EXT + "protect")

        folder = dest / "layers"
        folder.mkdir(parents=True, exist_ok=True)
        layer_rows = []
        compose_specs = []
        base_raster = None
        protect_raster = None
        group_numbers = count(1)

        def _read_member(member: str):
            return _decode_png_bytes(archive.read(member))

        if prot_member:
            protect_raster = _read_member(prot_member)
            transform.save(protect_raster, dest / "protect.png")

        def _visit(stack_node, groups: list[str], group_ids: list[int]):
            nonlocal base_raster
            if stack_node is None or not len(stack_node):
                name = groups[-1] if groups else "root"
                raise ValueError(f"Cannot convert empty OpenRaster group {name!r} to a layer layout")
            for node in reversed(stack_node):
                op = node.get("composite-op", "svg:src-over")
                if op not in ORA_TO_BLEND:
                    raise ValueError(f"Unsupported OpenRaster composite-op {op}")
                blend = ORA_TO_BLEND[op]
                x, y = int(node.get("x", 0)), int(node.get("y", 0))
                opacity = float(node.get("opacity", 1.0))
                visible = node.get("visibility", "visible") != "hidden"
                if node.tag == "stack":
                    name = node.get("name") or "Group"
                    if (
                        x or y or opacity != 1.0 or not visible or blend != "normal"
                        or node.get("isolation", "isolate") != "isolate"
                    ):
                        raise ValueError(f"Cannot convert OpenRaster group {name!r}: only visible, isolated, unmodified groups can round-trip")
                    _visit(node, groups + [name], group_ids + [next(group_numbers)])
                    continue
                if node.tag != "layer" or len(node):
                    raise ValueError("Unsupported OpenRaster layer extension")

                if not groups and node.get(EXT + "base") == "true" and base_raster is None and not layer_rows:
                    shown_base = _read_member(node.get("src"))
                    base_raster = _raster_to_rgba(shown_base, shown_base.bits)
                    transform.save(base_raster, dest / "base.png")
                    continue

                shown = _read_member(node.get("src"))
                shown_rgba = _raster_to_rgba(shown, shown.bits)
                idx_num = len(layer_rows) + 1
                stem = f"{idx_num:02d}"
                z_attr = node.get(EXT + "z")
                z_val = (int(z_attr) if z_attr.lstrip("-").isdigit() else float(z_attr)) if z_attr is not None else 0
                l_alpha = node.get(EXT + "alpha")

                row = {
                    "name": node.get("name") or stem,
                    "input": f"layers/{stem}.png",
                    "x": x,
                    "y": y,
                    "at": [x, y],
                    "z": z_val,
                    "opacity": opacity,
                    "visible": visible,
                    "blend": blend,
                    "groups": list(groups),
                }
                if groups:
                    row["group"] = groups[0] if len(groups) == 1 else list(groups)
                    row["group_ids"] = group_ids
                if l_alpha:
                    row["alpha"] = l_alpha
                layer_protect = None
                if member := node.get(EXT + "protect"):
                    layer_protect = _read_member(member)
                    row["protect"] = f"layers/{stem}-protect.png"
                    transform.save(layer_protect, dest / row["protect"])

                mask_r = None
                if EXT + "mask" in node.attrib:
                    raw_rgba = _read_member(node.get(EXT + "raw"))
                    raw_rgba = _raster_to_rgba(raw_rgba, raw_rgba.bits)
                    mask_raw = _read_member(node.get(EXT + "mask"))
                    _, m_band, _, _ = _as_mask_unit(mask_raw, (raw_rgba.size,), "ora mask")
                    mask_r = transform.Raster(m_band[..., None].copy(), "L")
                    # Verify rendered layer was not edited outside its editable mask by an external editor.
                    expected_shown = masked_raster(raw_rgba, mask_r)
                    # Accept either exact round or legacy PIL ImageChops.multiply ((a * m) // 255) for old ORA files.
                    if not np.array_equal(expected_shown.px, shown_rgba.px):
                        legacy_a = (raw_rgba.px[..., 3].astype(np.uint32) * m_band.astype(np.uint32)) // raw_rgba.maxv
                        legacy_ok = (
                            np.array_equal(raw_rgba.px[..., :3], shown_rgba.px[..., :3])
                            and np.array_equal(legacy_a.astype(shown_rgba.px.dtype), shown_rgba.px[..., 3])
                        )
                        if not legacy_ok:
                            raise ValueError("Rendered layer changed outside its editable mask")
                    row["mask"] = f"layers/{stem}-mask.png"
                    transform.save(mask_r, dest / row["mask"])
                    layer_raster = raw_rgba
                else:
                    layer_raster = shown_rgba

                if keep_source_modes and (EXT + "source") in node.attrib:
                    src_orig = _read_member(node.get(EXT + "source"))
                    # Verify expanded RGBA still matches layer_raster (no external edit).
                    if np.array_equal(_raster_to_rgba(src_orig, layer_raster.bits).px, layer_raster.px):
                        layer_raster = src_orig

                transform.save(layer_raster, dest / row["input"])
                layer_rows.append(row)
                compose_specs.append({
                    "image": layer_raster,
                    "mask": mask_r,
                    "protect": layer_protect,
                    "name": row["name"],
                    "x": x,
                    "y": y,
                    "z": 0,  # preserve exact stack.xml traversal order!
                    "blend": blend,
                    "opacity": opacity,
                    "visible": visible,
                    "groups": list(groups),
                    "group_ids": group_ids,
                    "alpha": l_alpha,
                })

        _visit(root.find("stack"), [], [])

        comp_r, _, _ = compose_layers(
            compose_specs,
            size=size,
            base=base_raster,
            background=background,
            protect=protect_raster,
            space=space,
            alpha=alpha,
            output_alpha=output_alpha,
            keep_base_alpha=keep_base_alpha,
        )
        (dest / "composite.png").write_bytes(_encode_png_bytes(comp_r))

        layout_out = {"schema": SCHEMA, "size": size, "space": space, "alpha": alpha, "layers": layer_rows}
        if base_raster is not None:
            layout_out["base"] = "base.png"
        if protect_raster is not None:
            layout_out["protect"] = "protect.png"
        if background not in (None, "transparent"):
            layout_out["background"] = background
        (dest / "layout.json").write_text(json.dumps(layout_out, indent=2, allow_nan=False) + "\n", encoding="utf-8")

        error = None
        if "mergedimage.png" in archive.namelist():
            merged = _read_member("mergedimage.png")
            merged_rgba = _raster_to_rgba(merged, comp_r.bits)
            if list(merged_rgba.size) != size:
                raise ValueError("Merged image dimensions differ from canvas")
            diff = np.abs(merged_rgba.px.astype(np.int64) - comp_r.px.astype(np.int64))
            error = [int(diff[..., c].max()) for c in range(4)]
        (dest / "roundtrip.json").write_text(
            json.dumps({"max_error_rgba": error, "offsets": [r["at"] for r in layer_rows]}, indent=2) + "\n",
            encoding="utf-8",
        )
    return folder


def write_composition(
    dest: Path,
    layers,
    *,
    name: str = "Artwork",
    size=None,
    base=None,
    background="transparent",
    protect=None,
    space: str = "srgb",
    alpha: str = "straight",
    output_alpha: str = "straight",
    bits="auto",
    keep_base_alpha: bool = False,
    keep_palette: bool = False,
    write_ora: bool = True,
    resplit: bool = False,
    resolve=None,
    exif: str = "apply",
    compress_level: int = 6,
    composite_override=None,
):
    """Run compose and write composite.png, layers.ora (when write_ora=True), layout.json, and optional contributions/."""
    import transform

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    if resplit:
        split = re_split(
            layers,
            size=size,
            base=base,
            background=background,
            protect=protect,
            space=space,
            alpha=alpha,
            bits=bits,
            resolve=resolve,
            exif=exif,
        )
        comp_r = split["composite"]
        layout_doc = split["layout"]
        # Re-obtain state for ORA packing if requested.
        if write_ora:
            _, _, state = compose_layers(
                layers, size=size, base=base, background=background, protect=protect,
                space=space, alpha=alpha, output_alpha=output_alpha, bits=bits,
                keep_base_alpha=keep_base_alpha, keep_palette=keep_palette, resolve=resolve, exif=exif,
            )
        else:
            state = None
        cdir = dest / "contributions"
        cdir.mkdir(exist_ok=True)
        contrib_rows = []
        for row in split["layers"]:
            leaf = f"contributions/{row['index'] + 1:02d}_{re.sub(r'[^a-zA-Z0-9._-]+', '_', row['name'])}.png"
            mleaf = f"contributions/{row['index'] + 1:02d}_{re.sub(r'[^a-zA-Z0-9._-]+', '_', row['name'])}_mask.png"
            transform.save(row["visible_rgba"], dest / leaf)
            transform.save(row["visible_mask"], dest / mleaf)
            contrib_rows.append({
                "index": row["index"],
                "name": row["name"],
                "file": leaf,
                "mask": mleaf,
                "visible_pixels": row["visible_pixels"],
                "occluded_pixels": row["occluded_pixels"],
                "clipped_pixels": row["clipped_pixels"],
                "visible_share": row["visible_share"],
            })
        layout_doc["resplit"] = {
            "reconstruction_max_diff": split["reconstruction_max_diff"],
            "layers": contrib_rows,
        }
    else:
        comp_r, layout_doc, state = compose_layers(
            layers,
            size=size,
            base=base,
            background=background,
            protect=protect,
            space=space,
            alpha=alpha,
            output_alpha=output_alpha,
            bits=bits,
            keep_base_alpha=keep_base_alpha,
            keep_palette=keep_palette,
            resolve=resolve,
            exif=exif,
        )

    if composite_override is not None:
        if composite_override.size != comp_r.size:
            raise ValueError("The supplied composite must match the canvas size.")
        comp_r = composite_override
    comp_bytes = _encode_png_bytes(comp_r, compress_level=compress_level)
    comp_path = dest / "composite.png"
    comp_path.write_bytes(comp_bytes)

    ora_path = None
    if write_ora and state is not None:
        rgba_for_ora = _raster_to_rgba(comp_r, layout_doc["bits"]) if comp_r.mode != "RGBA" else comp_r
        merged_bytes = comp_bytes if comp_r.mode == "RGBA" else _encode_png_bytes(rgba_for_ora, compress_level=compress_level)
        ora_path = pack_ora(
            dest / "layers.ora",
            rgba_for_ora,
            layout_doc,
            state,
            artwork_name=name,
            composite_bytes=merged_bytes,
            compress_level=compress_level,
        )

    (dest / "layout.json").write_text(json.dumps(layout_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return comp_path, ora_path, layout_doc


# ---------------------------------------------------------------- merged callers

def finish_masked_edit(folder: Path, source, fresh, mask, leaf: str, names=()):
    """Consolidated masked composite with protected outside pixels and preserved source alpha
    (replaces pixel_edits.finish). Writes changes.png, <leaf>, outside-diff.png and changes.json.
    """
    from PIL import Image, ImageChops
    import numpy as np
    import transform

    folder = Path(folder)
    src_im = source.convert("RGBA") if isinstance(source, Image.Image) else transform.to_pil(_raster_to_rgba(_as_raster(source), 8))
    fresh_im = fresh.convert("RGBA") if isinstance(fresh, Image.Image) else transform.to_pil(_raster_to_rgba(_as_raster(fresh), 8))
    mask_im = mask.convert("L") if isinstance(mask, Image.Image) else Image.fromarray(np.asarray(mask, dtype=np.uint8), "L")

    delta = fresh_im.copy()
    delta.putalpha(mask_im)
    delta.save(folder / "changes.png")

    mask_u8 = np.asarray(mask_im, dtype=np.uint8)
    protect_bool = mask_u8 == 0
    comp_r, _, _ = compose_layers(
        [{"image": fresh_im.convert("RGB"), "mask": mask_im, "blend": "normal", "opacity": 1.0}],
        size=src_im.size,
        base=src_im,
        protect=protect_bool,
        space="srgb",
        alpha="straight",
        keep_base_alpha=True,
        exif="ignore",
    )
    # Preserve exact RGB under source alpha==0 where mask > 0 too (matching Image.composite + putalpha(source.A)).
    src_arr = np.asarray(src_im, dtype=np.uint8)
    fresh_arr = np.asarray(fresh_im, dtype=np.uint8)
    res_px = comp_r.px
    zero_a_edited = (src_arr[..., 3] == 0) & (mask_u8 > 0)
    if np.any(zero_a_edited):
        mf = mask_u8[zero_a_edited, None].astype(np.float64) / 255.0
        res_px[zero_a_edited, :3] = np.floor(
            fresh_arr[zero_a_edited, :3].astype(np.float64) * mf
            + src_arr[zero_a_edited, :3].astype(np.float64) * (1.0 - mf)
            + 0.5
        ).astype(np.uint8)

    result = Image.fromarray(res_px, "RGBA")
    result.save(folder / leaf)

    diff = ImageChops.difference(result, src_im)
    largest = Image.new("L", src_im.size)
    for band in diff.split():
        largest = ImageChops.lighter(largest, band)
    outside = ImageChops.multiply(largest, mask_im.point(lambda v: 255 if v == 0 else 0))
    outside.save(folder / "outside-diff.png")
    n = src_im.width * src_im.height
    info = {
        "names": list(names),
        "changed_pixels": n - largest.histogram()[0],
        "outside_pixels": mask_im.histogram()[0],
        "outside_changed": n - outside.histogram()[0],
        "outside_max": outside.getextrema()[1],
        "alpha_max": diff.getchannel("A").getextrema()[1],
    }
    (folder / "changes.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    if info["outside_max"] or info["alpha_max"]:
        raise ValueError("Protected pixels or source alpha changed")
    return folder / leaf


def assemble_sheet(
    items: list[tuple[str, object]],
    out_path: Path,
    *,
    columns: int | None = None,
    ground_y_px: int | None = None,
    figure_height_px: int | None = None,
) -> Path:
    """Assemble labeled view or expression PNGs into a review contact sheet via compose_layers
    (consolidates sheet assembly in design_views, portraitset and multiview).
    """
    import numpy as np
    from PIL import Image, ImageDraw

    if not items:
        raise ValueError("cannot assemble an empty sheet")
    n = len(items)
    if columns is None:
        columns = n if n <= 4 else (3 if n <= 6 else 4)
    columns = max(1, min(columns, n))
    rows = (n + columns - 1) // columns

    pil_images = []
    for label, img in items:
        if isinstance(img, Path):
            with Image.open(img) as opened:
                im = opened.convert("RGBA")
        elif isinstance(img, Image.Image):
            im = img.convert("RGBA")
        else:
            im = Image.fromarray(np.asarray(img, dtype=np.uint8), mode="RGBA")
        pil_images.append((str(label), im))

    cell_w = max(im.width for _, im in pil_images)
    cell_h = max(im.height for _, im in pil_images)
    header_h = 28
    pad = 8
    sheet_w = columns * (cell_w + pad) + pad
    sheet_h = rows * (cell_h + header_h + pad) + pad

    backdrop = Image.new("RGBA", (sheet_w, sheet_h), (234, 236, 240, 255))
    draw = ImageDraw.Draw(backdrop)

    # Reusable cell backdrop template with optional alignment guides.
    cell_bg = Image.new("RGBA", (cell_w, cell_h), (247, 248, 250, 255))
    if ground_y_px is not None and 0 <= ground_y_px < cell_h:
        cell_draw = ImageDraw.Draw(cell_bg)
        cell_draw.line([(0, ground_y_px), (cell_w - 1, ground_y_px)], fill=(205, 212, 222, 255), width=1)
        if figure_height_px is not None:
            head_y = ground_y_px - figure_height_px
            if 0 <= head_y < cell_h:
                cell_draw.line([(0, head_y), (cell_w - 1, head_y)], fill=(215, 220, 228, 255), width=1)

    stack = []
    for idx, (label, im) in enumerate(pil_images):
        r, c = divmod(idx, columns)
        x0 = pad + c * (cell_w + pad)
        y0 = pad + r * (cell_h + header_h + pad)
        draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + header_h - 1], fill=(38, 42, 48, 255))
        draw.text((x0 + 8, y0 + 7), label, fill=(245, 247, 250, 255))
        ox = (cell_w - im.width) // 2
        oy = (cell_h - im.height) // 2
        stack.append({"image": cell_bg, "x": x0, "y": y0 + header_h, "z": 0, "blend": "normal"})
        stack.append({"image": im, "x": x0 + ox, "y": y0 + header_h + oy, "z": 1, "blend": "normal"})

    comp_r, _, _ = compose_layers(stack, size=(sheet_w, sheet_h), base=backdrop, space="srgb", exif="ignore")
    Image.fromarray(comp_r.px[..., :3], "RGB").save(out_path, format="PNG")
    return out_path


def guide_sheet(items: list[tuple[str, Path]], guides: dict, size, spec: dict, path: Path) -> Path:
    """Body views side by side with horizontal guide lines at fractions of figure height via compose_layers
    (consolidates refset.guide_sheet).
    """
    from PIL import Image, ImageDraw

    w, h = size
    fig_h = h * spec["defaults"]["figure_scale"]
    ground = h * spec["defaults"]["ground_ratio"]
    sheet_w, sheet_h = w * len(items), h + 28

    stack = []
    for i, (label, p) in enumerate(items):
        with Image.open(p) as im:
            rgb_im = im.convert("RGB")
        stack.append({"image": rgb_im, "name": str(label), "x": i * w, "y": 28, "z": 0, "blend": "normal"})

    overlay = Image.new("RGBA", (sheet_w, sheet_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for name, frac in guides.items():
        y = 28 + ground - frac * fig_h
        color = (255, 64, 64, 255) if name in ("head_top", "eye") else (64, 120, 255, 255)
        draw.line([(0, y), (sheet_w, y)], fill=color, width=1)
        draw.text((4, y - 12), name, fill=(200, 30, 30, 255))
    draw.line([(0, 28 + ground), (sheet_w, 28 + ground)], fill=(0, 0, 0, 255), width=2)
    for i, (label, _) in enumerate(items):
        draw.text((i * w + 8, 8), label, fill=(20, 20, 20, 255))
    stack.append({"image": overlay, "name": "guides", "x": 0, "y": 0, "z": 1, "blend": "normal"})

    comp_r, _, _ = compose_layers(
        stack, size=(sheet_w, sheet_h), background=[250, 250, 250, 255], space="srgb", exif="ignore"
    )
    Image.fromarray(comp_r.px[..., :3], "RGB").save(path)
    return path


def _export_indexed_layers(job: dict, dest: Path, layers: list[dict], paths: list[Path], size):
    from PIL import Image, ImageOps
    import indexed

    def _read_rgba(p: Path):
        with Image.open(p) as img:
            return ImageOps.exif_transpose(img).convert("RGBA")

    entries = [
        {
            "name": v.get("name", path.stem),
            "offset": v.get("at", [v.get("x", 0), v.get("y", 0)]),
            "visible": v.get("visible", True),
            "opacity": v.get("opacity", 1),
            **{key: v[key] for key in ("group", "groups", "group_ids") if v.get(key)},
        }
        for v, path in zip(layers, paths)
    ]
    indexed.export(job, dest, map(_read_rgba, paths), entries, canvas=list(size))


def run_legacy_layers(job: dict, dest: Path, resolve) -> Path:
    """Consolidated implementation of legacy `kind: "layers"` (formerly sprites._layers)."""
    from PIL import Image
    import raster_layers
    from transform import display_size

    want_indexed = "indexed" in job
    dest = Path(dest)

    if "input" in job:
        source = Path(resolve(job["input"]))
        if source.suffix.lower() == ".ora":
            folder = raster_layers.unpack(source, dest)
            if want_indexed:
                layout = json.loads((dest / "layout.json").read_text(encoding="utf-8"))
                _export_indexed_layers(
                    job, dest, layout["layers"], [dest / v["input"] for v in layout["layers"]], layout["size"]
                )
            return folder
        if source.suffix.lower() != ".json":
            raise ValueError("layers input expects .ora or layout.json")
        import shapes
        raw_layout = json.loads(source.read_text(encoding="utf-8-sig"))
        clean_layers = []
        for row in raw_layout.get("layers", []):
            if isinstance(row, dict):
                clean_layers.append({k: v for k, v in row.items() if k in LAYER_KEYS})
            else:
                clean_layers.append(row)
        layout = {"layers": clean_layers}
        for k in ("size", "space", "alpha", "background"):
            if k in raw_layout:
                layout[k] = raw_layout[k]
        shapes.validate({"layers": clean_layers}, shapes.LEGACY["layers"])
        job = {**layout, **job}

        def get(path):
            local = (source.parent / path).resolve()
            if not local.is_relative_to(source.parent):
                raise ValueError("layer path outside layout folder")
            return resolve(local)
    else:
        get = resolve

    layers = job.get("layers")
    if not layers:
        raise ValueError("provide at least one layer")
    layers = [{"input": v} if isinstance(v, str) else dict(v) for v in layers]
    paths = [Path(get(v.get("image", v.get("input")))) for v in layers]
    with Image.open(paths[0]) as first:
        default_size = display_size(first)
    raw_size = job.get("size", default_size)
    if (
        not isinstance(raw_size, (list, tuple))
        or len(raw_size) != 2
        or any(type(d) is not int or d < 1 for d in raw_size)
    ):
        raise ValueError("size must be [width, height] integers >= 1")
    w, h = raw_size
    if want_indexed:
        _export_indexed_layers(job, dest, layers, paths, (w, h))
    return raster_layers.pack(job, layers, paths, get, (w, h), dest)

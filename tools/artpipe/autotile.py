"""CPU autotile sets from paired swatches, with optional named neighbour edges."""

import math
from pathlib import Path


FIELDS = ("input transition mask mode tile_size margin spacing columns corner_rule border feather "
          "extrude name preview signatures edge_sources even_light")
REQUIRED = "input transition"

SCHEMA = "artpipe.autotile.v1"
MODES = ("edge16", "blob47")
CORNER_RULES = ("round", "square", "bevel")
FEATHERS = ("smooth", "linear", "hard")

DEFAULTS = {
    "mode": "blob47",
    "tile_size": None,
    "margin": 0,
    "spacing": 0,
    "columns": None,
    "corner_rule": "round",
    "border": 0.25,
    "feather": "smooth",
    "extrude": False,
    "name": "autotile",
    "preview": True,
}

_ALLOWED_KEYS = frozenset(FIELDS.split()) | {"id", "kind", "seed"}

# Clockwise 8-neighbor bitmask order [N, NE, E, SE, S, SW, W, NW].
BIT_N = 1 << 0
BIT_NE = 1 << 1
BIT_E = 1 << 2
BIT_SE = 1 << 3
BIT_S = 1 << 4
BIT_SW = 1 << 5
BIT_W = 1 << 6
BIT_NW = 1 << 7

BIT_ORDER = {
    "N": BIT_N,
    "NE": BIT_NE,
    "E": BIT_E,
    "SE": BIT_SE,
    "S": BIT_S,
    "SW": BIT_SW,
    "W": BIT_W,
    "NW": BIT_NW,
}
_ORDERED_DIRS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
_CARDINAL_MASK = BIT_N | BIT_E | BIT_S | BIT_W

# Deterministic 8x6 occupancy map exercising isolated tiles, bridges, coasts, outer and inner corners.
_PREVIEW_GRID = (
    (0, 0, 0, 0, 0, 0, 0, 0),
    (0, 1, 0, 1, 1, 1, 0, 0),
    (0, 0, 0, 1, 1, 1, 1, 0),
    (0, 1, 1, 1, 0, 1, 1, 0),
    (0, 1, 0, 1, 1, 1, 0, 0),
    (0, 0, 0, 0, 0, 0, 0, 0),
)


def gate_mask(raw_mask: int, mode: str = "blob47") -> int:
    """Apply corner gating to an 8-neighbor bitmask (0..255).

    In 'blob47' mode, a corner bit is kept only when both adjacent cardinal edges are set.
    In 'edge16' mode, only the four cardinal edge bits (N, E, S, W) are kept.
    """
    if type(raw_mask) is not int or not 0 <= raw_mask <= 255:
        raise ValueError("raw_mask must be an integer in 0..255")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {list(MODES)}")
    cardinal = raw_mask & _CARDINAL_MASK
    if mode == "edge16":
        return cardinal
    gated = cardinal
    if (raw_mask & BIT_NE) and (raw_mask & BIT_N) and (raw_mask & BIT_E):
        gated |= BIT_NE
    if (raw_mask & BIT_SE) and (raw_mask & BIT_S) and (raw_mask & BIT_E):
        gated |= BIT_SE
    if (raw_mask & BIT_SW) and (raw_mask & BIT_S) and (raw_mask & BIT_W):
        gated |= BIT_SW
    if (raw_mask & BIT_NW) and (raw_mask & BIT_N) and (raw_mask & BIT_W):
        gated |= BIT_NW
    return gated


def canonical_masks(mode: str = "blob47") -> tuple[int, ...]:
    """Return the sorted tuple of canonical masks (16 for edge16, 47 for blob47)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {list(MODES)}")
    return tuple(sorted({gate_mask(m, mode) for m in range(256)}))


def build_mask_lookup(mode: str = "blob47") -> tuple[tuple[int, ...], list[int]]:
    """Build (canonical_masks, mask_to_tile[0..255]) for the selected mode."""
    masks = canonical_masks(mode)
    index_by_mask = {mask: idx for idx, mask in enumerate(masks)}
    lookup = [index_by_mask[gate_mask(raw, mode)] for raw in range(256)]
    return masks, lookup


def _is_int(value) -> bool:
    return type(value) is int


def _parse(job: dict) -> dict:
    if not isinstance(job, dict):
        raise ValueError("autotile job must be a mapping")
    extras = sorted(set(job) - _ALLOWED_KEYS)
    if extras:
        raise ValueError(f"unsupported autotile keys: {extras}")

    mode = job.get("mode", "custom" if "signatures" in job else DEFAULTS["mode"])
    if mode == "custom" or "signatures" in job or "edge_sources" in job:
        import autotile_edges
        autotile_edges.validate(job)
    elif not isinstance(mode, str) or mode not in MODES:
        raise ValueError(f"mode must be one of {list(MODES)} or custom with signatures")

    tile_size = job.get("tile_size", DEFAULTS["tile_size"])
    if tile_size is not None:
        if _is_int(tile_size):
            if not 4 <= tile_size <= 2048:
                raise ValueError("tile_size must be an integer in 4..2048 or [width, height]")
            tile_size = (tile_size, tile_size)
        elif (
            isinstance(tile_size, list)
            and len(tile_size) == 2
            and all(_is_int(v) and 4 <= v <= 2048 for v in tile_size)
        ):
            tile_size = (tile_size[0], tile_size[1])
        else:
            raise ValueError("tile_size must be an integer in 4..2048 or [width, height]")
        if mode == "custom" and min(tile_size) < 5:
            raise ValueError("signatures need at least 5x5 to leave space between edge strips")

    margin = job.get("margin", DEFAULTS["margin"])
    if not _is_int(margin) or not 0 <= margin <= 1024:
        raise ValueError("margin must be an integer in 0..1024")

    spacing = job.get("spacing", DEFAULTS["spacing"])
    if not _is_int(spacing) or not 0 <= spacing <= 1024:
        raise ValueError("spacing must be an integer in 0..1024")

    columns = job.get("columns", DEFAULTS["columns"])
    if columns is not None and (not _is_int(columns) or columns < 1):
        raise ValueError("columns must be a positive integer")

    corner_rule = job.get("corner_rule", DEFAULTS["corner_rule"])
    if not isinstance(corner_rule, str) or corner_rule not in CORNER_RULES:
        raise ValueError(f"corner_rule must be one of {list(CORNER_RULES)}")

    border = job.get("border", DEFAULTS["border"])
    if (
        isinstance(border, bool)
        or not isinstance(border, (int, float))
        or not math.isfinite(border)
        or not 0.0 < border <= 0.5
    ):
        raise ValueError("border must be a finite number in (0, 0.5]")

    feather = job.get("feather", DEFAULTS["feather"])
    if not isinstance(feather, str) or feather not in FEATHERS:
        raise ValueError(f"feather must be one of {list(FEATHERS)}")

    extrude = job.get("extrude", DEFAULTS["extrude"])
    if type(extrude) is not bool:
        raise ValueError("extrude must be a boolean")
    if extrude and (margin < 1 or spacing < 2):
        raise ValueError("extrude requires margin >= 1 and spacing >= 2")

    name = job.get("name", DEFAULTS["name"])
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a nonempty string")

    preview = job.get("preview", DEFAULTS["preview"])
    if type(preview) is not bool:
        raise ValueError("preview must be a boolean")

    if type(job.get("even_light", False)) is not bool:
        raise ValueError("even_light must be a boolean")
    if job.get("even_light") and mode == "custom":
        raise ValueError("even_light changes the edges that signatures take from the swatches; send the swatches through phototile first")

    return {
        "mode": mode,
        "tile_size": tile_size,
        "margin": margin,
        "spacing": spacing,
        "columns": columns,
        "corner_rule": corner_rule,
        "border": float(border),
        "feather": feather,
        "extrude": extrude,
        "name": name.strip(),
        "preview": preview,
    }


def validate(job: dict) -> None:
    """Lightweight stdlib-only preflight check; paths and image headers are checked by core."""
    _parse(job)


_FEATHER_UNSET = object()


def _resolve_feather(job, cfg, base, transition):
    """Choose automatic hard feathering from the existing pixel-art measurement."""
    import sprites

    requested = job.get("feather") if "feather" in job else None
    pixel_exact, report = sprites._pixel_exact_choice([base, transition], None, resampling="lanczos")
    selected = cfg["feather"] if requested is not None else ("hard" if pixel_exact else cfg["feather"])
    report.update({
        "requested": requested,
        "auto": requested is None,
        "auto_selected": requested is None and pixel_exact,
        "enabled": selected == "hard",
        "resampling": "nearest" if selected == "hard" else "lanczos",
        "selected_feather": selected,
        "pixel_art": pixel_exact,
    })
    pixel_art_inputs = any(style == "pixel_art" for style in report.get("input_styles", []))
    notes = []
    if requested is None and pixel_exact:
        notes.append("Both swatches measured as pixel art; feather='hard' and NEAREST resampling were selected automatically.")
    elif requested is not None and pixel_art_inputs and requested != "hard":
        notes.append(f"A swatch measured as pixel art; explicit feather={requested!r} was kept. "
                     "Use feather='hard' for NEAREST resampling and an exact palette.")
    return {**cfg, "feather": selected}, {"feather_report": report, "warnings": notes}


def tile_weight_mask(
    width: int,
    height: int,
    mask: int,
    *,
    corner_rule: str = "round",
    border: float = 0.25,
    feather: str = "smooth",
    custom_mask=None,
):
    """Compute a float64 blend weight array in [0, 1] of shape (height, width).

    1.0 selects the base swatch and 0.0 selects the transition swatch.
    Boundary weights depend strictly on the edge bit and its two touching corner bits,
    ensuring pixel-exact seams across every valid Wang/blob tile adjacency.
    """
    import numpy as np

    if min(width, height) < 4:
        raise ValueError("tile dimensions must be at least 4x4")
    b = max(1.0, float(border) * min(width, height))
    d_n = np.arange(height, dtype=np.float64)[:, None]
    d_s = (height - 1.0) - d_n
    d_w = np.arange(width, dtype=np.float64)[None, :]
    d_e = (width - 1.0) - d_w

    has_n = bool(mask & BIT_N)
    has_e = bool(mask & BIT_E)
    has_s = bool(mask & BIT_S)
    has_w = bool(mask & BIT_W)
    has_ne = bool(mask & BIT_NE)
    has_se = bool(mask & BIT_SE)
    has_sw = bool(mask & BIT_SW)
    has_nw = bool(mask & BIT_NW)

    dist = np.full((height, width), b, dtype=np.float64)

    # Missing cardinal edges cut inward from the tile boundary.
    if not has_n:
        dist = np.minimum(dist, d_n)
    if not has_s:
        dist = np.minimum(dist, d_s)
    if not has_w:
        dist = np.minimum(dist, d_w)
    if not has_e:
        dist = np.minimum(dist, d_e)

    # Outer corners where both adjacent cardinal edges are absent.
    outer_corners = (
        (not has_n and not has_w, d_n, d_w),
        (not has_n and not has_e, d_n, d_e),
        (not has_s and not has_w, d_s, d_w),
        (not has_s and not has_e, d_s, d_e),
    )
    if corner_rule != "square":
        for active, dv, dh in outer_corners:
            if not active:
                continue
            box = (dv < b) & (dh < b)
            if corner_rule == "round":
                d_outer = np.maximum(0.0, b - np.hypot(b - dv, b - dh))
            elif corner_rule == "bevel":
                d_outer = np.maximum(0.0, dv + dh - b)
            else:
                raise ValueError(f"unknown corner_rule {corner_rule!r}")
            dist = np.where(box, np.minimum(dist, d_outer), dist)

    # Inner corners where both adjacent cardinal edges are present, but diagonal is absent.
    inner_corners = (
        (has_n and has_w and not has_nw, d_n, d_w),
        (has_n and has_e and not has_ne, d_n, d_e),
        (has_s and has_w and not has_sw, d_s, d_w),
        (has_s and has_e and not has_se, d_s, d_e),
    )
    for active, dv, dh in inner_corners:
        if not active:
            continue
        if corner_rule == "round":
            d_inner = np.hypot(dv, dh)
        elif corner_rule == "square":
            d_inner = np.maximum(dv, dh)
        elif corner_rule == "bevel":
            d_inner = dv + dh
        else:
            raise ValueError(f"unknown corner_rule {corner_rule!r}")
        dist = np.minimum(dist, d_inner)

    t = np.clip(dist / b, 0.0, 1.0)
    if feather == "smooth":
        weight = t * t * (3.0 - 2.0 * t)
    elif feather == "linear":
        weight = t
    elif feather == "hard":
        weight = np.where(t >= 0.5, 1.0, 0.0)
    else:
        raise ValueError(f"unknown feather {feather!r}")

    if custom_mask is not None:
        h = np.asarray(custom_mask, dtype=np.float64)
        if h.shape != (height, width):
            raise ValueError("custom mask dimensions must match tile dimensions")
        h = np.clip(h, 0.0, 1.0)
        # Preserve exact 0 at boundary and exact 1 in interior while modulating the transition band.
        weight = np.clip(weight + (h - 0.5) * 2.0 * np.minimum(weight, 1.0 - weight), 0.0, 1.0)

    return weight


def _blend_rgba(base_arr, trans_arr, weight):
    """Premultiplied-alpha linear blend of two uint8 RGBA arrays with weight in [0, 1]."""
    import numpy as np

    w = weight[..., None]
    inv = 1.0 - w
    a0 = trans_arr[..., 3:4].astype(np.float64) / 255.0
    a1 = base_arr[..., 3:4].astype(np.float64) / 255.0
    rgb0 = trans_arr[..., :3].astype(np.float64) * a0
    rgb1 = base_arr[..., :3].astype(np.float64) * a1

    a_out = w * a1 + inv * a0
    rgb_pre = w * rgb1 + inv * rgb0
    safe_a = np.where(a_out > 1e-8, a_out, 1.0)
    rgb_out = np.where(a_out > 1e-8, rgb_pre / safe_a, 0.0)

    rgba = np.concatenate([np.clip(rgb_out, 0.0, 255.0), np.clip(a_out * 255.0, 0.0, 255.0)], axis=-1)
    pixels = np.floor(rgba + 0.5).astype(np.uint8)
    pixels[pixels[..., 3] == 0] = 0
    return pixels


def _mean_hex(rgba_arr) -> str:
    import numpy as np

    alpha = rgba_arr[..., 3] > 0
    if np.any(alpha):
        mean = rgba_arr[alpha, :3].mean(axis=0)
    else:
        mean = rgba_arr[..., :3].mean(axis=(0, 1))
    r, g, b = (int(round(float(c))) for c in mean)
    return f"#{r:02x}{g:02x}{b:02x}"


def _build_preview(tiles, trans_img, lookup, mode, feather="smooth"):
    from PIL import Image

    tw, th = trans_img.size
    rows = len(_PREVIEW_GRID)
    cols = len(_PREVIEW_GRID[0])
    canvas = Image.new("RGBA", (cols * tw, rows * th))

    def cell(r, c):
        if 0 <= r < rows and 0 <= c < cols:
            return _PREVIEW_GRID[r][c]
        return 0

    for r in range(rows):
        for c in range(cols):
            if _PREVIEW_GRID[r][c] == 0:
                canvas.paste(trans_img, (c * tw, r * th))
                continue
            raw = 0
            if cell(r - 1, c):
                raw |= BIT_N
            if cell(r - 1, c + 1):
                raw |= BIT_NE
            if cell(r, c + 1):
                raw |= BIT_E
            if cell(r + 1, c + 1):
                raw |= BIT_SE
            if cell(r + 1, c):
                raw |= BIT_S
            if cell(r + 1, c - 1):
                raw |= BIT_SW
            if cell(r, c - 1):
                raw |= BIT_W
            if cell(r - 1, c - 1):
                raw |= BIT_NW
            idx = lookup[raw]
            canvas.paste(tiles[idx], (c * tw, r * th))

    if max(canvas.size) > 2048:
        resample = Image.Resampling.NEAREST if feather == "hard" else Image.Resampling.LANCZOS
        canvas.thumbnail((2048, 2048), resample)
    return canvas


def evened(image):
    """A swatch under even light that repeats without a seam, as phototile makes it."""
    from PIL import Image
    from capabilities.phototile.run import even_light
    from visual import seamless
    import numpy as np

    if image.convert("RGBA").getchannel("A").getextrema()[0] < 255:
        raise ValueError("even_light needs swatches without transparency")
    return Image.fromarray(seamless(Image.fromarray(even_light(np.asarray(image.convert("RGB")))[0])))


def compose_tileset(
    base_img,
    transition_img,
    *,
    mask_img=None,
    mode: str = "blob47",
    tile_size=None,
    margin: int = 0,
    spacing: int = 0,
    columns=None,
    corner_rule: str = "round",
    border: float = 0.25,
    feather=_FEATHER_UNSET,
    extrude: bool = False,
    name: str = "autotile",
    preview: bool = True,
) -> dict:
    """Compose an autotile sheet, lookup table, and optional seam preview."""
    import numpy as np
    from PIL import Image
    import sprites

    parse_job = {
        "mode": mode,
        "tile_size": list(tile_size) if isinstance(tile_size, tuple) else tile_size,
        "margin": margin,
        "spacing": spacing,
        "columns": columns,
        "corner_rule": corner_rule,
        "border": border,
        "extrude": extrude,
        "name": name,
        "preview": preview,
    }
    if feather is not _FEATHER_UNSET:
        parse_job["feather"] = feather
    cfg = _parse(parse_job)

    base = base_img.convert("RGBA")
    trans = transition_img.convert("RGBA")
    if base.size != trans.size:
        raise ValueError(
            f"swatch dimensions must match: base is {base.width}x{base.height}, "
            f"transition is {trans.width}x{trans.height}"
        )
    if min(base.size) < 4:
        raise ValueError(f"swatch dimensions must be at least 4x4, got {base.width}x{base.height}")

    custom_gray = None
    if mask_img is not None:
        if mask_img.size != base.size:
            raise ValueError(
                f"mask dimensions must match swatches: base is {base.width}x{base.height}, "
                f"mask is {mask_img.width}x{mask_img.height}"
            )
        custom_gray = mask_img.convert("L")

    cfg, feather_meta = _resolve_feather(
        {} if feather is _FEATHER_UNSET else {"feather": feather}, cfg, base, trans,
    )
    tw, th = cfg["tile_size"] if cfg["tile_size"] is not None else base.size
    tw = sprites._int(tw, "tile width", 4)
    th = sprites._int(th, "tile height", 4)
    resample = Image.Resampling.NEAREST if cfg["feather"] == "hard" else Image.Resampling.LANCZOS
    if base.size != (tw, th):
        base = base.resize((tw, th), resample)
        trans = trans.resize((tw, th), resample)
        if custom_gray is not None:
            custom_gray = custom_gray.resize((tw, th), resample)

    base_arr = np.asarray(base, dtype=np.uint8)
    trans_arr = np.asarray(trans, dtype=np.uint8)
    mask_arr = (
        np.asarray(custom_gray, dtype=np.float64) / 255.0 if custom_gray is not None else None
    )

    masks, lookup = build_mask_lookup(cfg["mode"])

    def tiles():
        for canonical in masks:
            weight = tile_weight_mask(tw, th, canonical, corner_rule=cfg["corner_rule"],
                                      border=cfg["border"], feather=cfg["feather"], custom_mask=mask_arr)
            pixels = _blend_rgba(base_arr, trans_arr, weight)
            neighbors = {d: int(bool(canonical & BIT_ORDER[d])) for d in _ORDERED_DIRS}
            yield pixels, dict(mask=canonical, neighbors=neighbors)

    result = _assemble(cfg, (tw, th), len(masks), tiles())
    result["meta"].update({
        "corner_rule": cfg["corner_rule"],
        "corner_gating": True,
        "bit_order": dict(BIT_ORDER),
        "mask_to_tile": lookup,
    })
    result["meta"].update(feather_meta)
    if cfg["preview"]:
        result["preview"] = _build_preview(result["tiles"], trans, lookup, cfg["mode"], cfg["feather"])
    return result


def _assemble(cfg, size, tile_count, tiles):
    """Pack either family, enforcing the pixel budget before generating variants."""
    import numpy as np
    from PIL import Image
    import sprites

    tw, th = size
    default_cols = 4 if cfg["mode"] == "edge16" else 8
    cols = min(tile_count, sprites._int(cfg["columns"] or default_cols, "columns", 1))
    rows = math.ceil(tile_count / cols)

    m = sprites._int(cfg["margin"], "margin", 0)
    sp = sprites._int(cfg["spacing"], "spacing", 0)
    sheet_w = 2 * m + cols * tw + (cols - 1) * sp
    sheet_h = 2 * m + rows * th + (rows - 1) * sp
    if sheet_w * sheet_h > 16384**2:
        raise ValueError(f"tileset {sheet_w}x{sheet_h} exceeds maximum 16384x16384 pixel budget")

    sheet = Image.new("RGBA", (sheet_w, sheet_h), (0, 0, 0, 0))
    pad = min(m, sp // 2) if cfg["extrude"] else 0

    tile_images = []
    tile_entries = []

    for idx, (pixels, fields) in enumerate(tiles):
        tile_img = Image.fromarray(pixels, mode="RGBA")
        tile_images.append(tile_img)

        col = idx % cols
        row = idx // cols
        x = m + col * (tw + sp)
        y = m + row * (th + sp)
        if pad > 0:
            padded = np.pad(pixels, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
            sheet.paste(Image.fromarray(padded, mode="RGBA"), (x - pad, y - pad))
        else:
            sheet.paste(tile_img, (x, y))

        tile_entries.append({**fields, "index": idx, "col": col, "row": row,
                             "atlas_coords": [col, row], "rect": {"x": x, "y": y, "w": tw, "h": th}})

    meta = {
        "schema": SCHEMA,
        "name": cfg["name"],
        "mode": cfg["mode"],
        "border": cfg["border"],
        "feather": cfg["feather"],
        "extrude": cfg["extrude"],
        "extrude_px": pad,
        "image": "tileset.png",
        "tile_count": tile_count,
        "tile_size": {"w": tw, "h": th},
        "sheet_size": {"w": sheet_w, "h": sheet_h},
        "columns": cols,
        "rows": rows,
        "margin": m,
        "spacing": sp,
        "tiles": tile_entries,
    }

    return dict(sheet=sheet, meta=meta, preview=None, tiles=tile_images)


def autotile(job: dict, dest: Path, resolve: callable, render: callable) -> Path:
    """Artpipe step entrypoint: compose a tileset on CPU."""
    import sprites

    del render
    cfg = _parse(job)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    base_img = sprites._read(resolve(job["input"]))
    trans_img = sprites._read(resolve(job["transition"]))
    mask_img = sprites._read(resolve(job["mask"])) if job.get("mask") else None

    if job.get("even_light"):
        base_img, trans_img = evened(base_img), evened(trans_img)
    if cfg["mode"] == "custom":
        import autotile_edges
        result = autotile_edges.compose(job, cfg, base_img, trans_img, mask_img, resolve)
    else:
        compose_cfg = dict(cfg)
        if "feather" not in job:
            compose_cfg.pop("feather")
        result = compose_tileset(base_img, trans_img, mask_img=mask_img, **compose_cfg)

    if job.get("even_light"):
        result["meta"]["even_light"] = True
    sheet_path = dest / "tileset.png"
    result["sheet"].save(sheet_path)
    sprites._json(dest / "autotile.json", result["meta"])
    if result["preview"] is not None:
        result["preview"].save(dest / "preview.png")
    return sheet_path

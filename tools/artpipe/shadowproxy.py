"""CPU shadow-only proxy GLBs, contact-shadow decals, and lit alpha-mask card upgrades."""

from __future__ import annotations

import io
import json
import math
import struct
from pathlib import Path

import depth_map

FIELDS = (
    "input depth normal diorama normals "
    "proxy height thickness cross_planes capsule_segments max_triangles alpha_threshold "
    "decal_mode decal_size decal_softness decal_opacity decal_scale "
    "lit_card alpha_cutoff roughness filter"
)
REQUIRED = "input"

PROXY_MODES = ("crossed", "hull", "capsule")
DECAL_MODES = ("radial", "alpha")
FILTER_MODES = ("linear", "nearest")

DEFAULTS = {
    "proxy": "hull",
    "height": 1.0,
    "thickness": 0.25,
    "cross_planes": 2,
    "capsule_segments": 16,
    "max_triangles": 1500,
    "alpha_threshold": 0.5,
    "decal_mode": "radial",
    "decal_size": 256,
    "decal_softness": 0.35,
    "decal_opacity": 0.7,
    "decal_scale": 1.0,
    "lit_card": True,
    "alpha_cutoff": 0.5,
    "roughness": 0.85,
    "filter": "linear",
}

CHOICES = {
    "proxy": list(PROXY_MODES),
    "decal_mode": list(DECAL_MODES),
    "filter": list(FILTER_MODES),
}

_ALLOWED_KEYS = frozenset(FIELDS.split()) | {"id", "kind", "seed"}
_GLB_MAGIC = b"glTF"
_CHUNK_JSON = b"JSON"
_CHUNK_BIN = b"BIN\x00"


def _is_int(value) -> bool:
    return type(value) is int


def _is_num(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _parse(job: dict) -> dict:
    if not isinstance(job, dict):
        raise ValueError("shadowproxy job must be a mapping")
    extras = sorted(set(job) - _ALLOWED_KEYS)
    if extras:
        raise ValueError(f"unsupported shadowproxy keys: {extras}")

    proxy = job.get("proxy", DEFAULTS["proxy"])
    if not isinstance(proxy, str) or proxy not in PROXY_MODES:
        raise ValueError(f"proxy must be one of {list(PROXY_MODES)}")

    height = job.get("height", DEFAULTS["height"])
    if not _is_num(height) or height <= 0:
        raise ValueError("height must be a finite positive number")

    thickness = job.get("thickness", DEFAULTS["thickness"])
    if not _is_num(thickness) or thickness <= 0:
        raise ValueError("thickness must be a finite positive number")

    cross_planes = job.get("cross_planes", DEFAULTS["cross_planes"])
    if not _is_int(cross_planes) or not 2 <= cross_planes <= 6:
        raise ValueError("cross_planes must be an integer in 2..6")

    capsule_segments = job.get("capsule_segments", DEFAULTS["capsule_segments"])
    if not _is_int(capsule_segments) or not 8 <= capsule_segments <= 64:
        raise ValueError("capsule_segments must be an integer in 8..64")

    max_triangles = job.get("max_triangles", DEFAULTS["max_triangles"])
    if not _is_int(max_triangles) or not 4 <= max_triangles <= 50000:
        raise ValueError("max_triangles must be an integer in 4..50000")
    if proxy == "hull" and max_triangles < 12:
        raise ValueError("hull proxy requires max_triangles >= 12")
    if proxy == "crossed" and max_triangles < 2 * cross_planes:
        raise ValueError(f"crossed proxy with {cross_planes} planes requires max_triangles >= {2 * cross_planes}")

    alpha_threshold = job.get("alpha_threshold", DEFAULTS["alpha_threshold"])
    if not _is_num(alpha_threshold) or not 0.0 < alpha_threshold < 1.0:
        raise ValueError("alpha_threshold must be a finite number in (0, 1)")

    decal_mode = job.get("decal_mode", DEFAULTS["decal_mode"])
    if not isinstance(decal_mode, str) or decal_mode not in DECAL_MODES:
        raise ValueError(f"decal_mode must be one of {list(DECAL_MODES)}")

    decal_size = job.get("decal_size", DEFAULTS["decal_size"])
    if not _is_int(decal_size) or not 32 <= decal_size <= 2048:
        raise ValueError("decal_size must be an integer in 32..2048")

    decal_softness = job.get("decal_softness", DEFAULTS["decal_softness"])
    if not _is_num(decal_softness) or not 0.0 <= decal_softness <= 1.0:
        raise ValueError("decal_softness must be a finite number in [0, 1]")

    decal_opacity = job.get("decal_opacity", DEFAULTS["decal_opacity"])
    if not _is_num(decal_opacity) or not 0.0 < decal_opacity <= 1.0:
        raise ValueError("decal_opacity must be a finite number in (0, 1]")

    decal_scale = job.get("decal_scale", DEFAULTS["decal_scale"])
    if not _is_num(decal_scale) or not 0.1 <= decal_scale <= 4.0:
        raise ValueError("decal_scale must be a finite number in [0.1, 4.0]")

    lit_card = job.get("lit_card", DEFAULTS["lit_card"])
    if type(lit_card) is not bool:
        raise ValueError("lit_card must be a boolean")

    alpha_cutoff = job.get("alpha_cutoff", DEFAULTS["alpha_cutoff"])
    if not _is_num(alpha_cutoff) or not 0.0 < alpha_cutoff < 1.0:
        raise ValueError("alpha_cutoff must be a finite number in (0, 1)")

    roughness = job.get("roughness", DEFAULTS["roughness"])
    if not _is_num(roughness) or not 0.0 <= roughness <= 1.0:
        raise ValueError("roughness must be a finite number in [0, 1]")

    filter_mode = job.get("filter", DEFAULTS["filter"])
    if not isinstance(filter_mode, str) or filter_mode not in FILTER_MODES:
        raise ValueError(f"filter must be one of {list(FILTER_MODES)}")

    if "normals" in job:
        normals = job["normals"]
        if not job.get("diorama"):
            raise ValueError("normals requires diorama")
        if not isinstance(normals, list) or not normals:
            raise ValueError("normals must be a non-empty list of image paths or nulls")
        for idx, item in enumerate(normals):
            if item is not None and (not isinstance(item, str) or not item.strip()):
                raise ValueError(f"normals[{idx}] must be a non-empty path string or null")

    return {
        "proxy": proxy,
        "height": float(height),
        "thickness": float(thickness),
        "cross_planes": cross_planes,
        "capsule_segments": capsule_segments,
        "max_triangles": max_triangles,
        "alpha_threshold": float(alpha_threshold),
        "decal_mode": decal_mode,
        "decal_size": decal_size,
        "decal_softness": float(decal_softness),
        "decal_opacity": float(decal_opacity),
        "decal_scale": float(decal_scale),
        "lit_card": lit_card,
        "alpha_cutoff": float(alpha_cutoff),
        "roughness": float(roughness),
        "filter": filter_mode,
    }


def validate(job: dict) -> None:
    """Lightweight stdlib-only preflight validation; paths/references are checked by core."""
    _parse(job)


def _write_glb(path: Path, doc: dict, binary: bytearray) -> Path:
    header = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode("utf-8")
    header += b" " * (-len(header) % 4)
    binary.extend(b"\x00" * (-len(binary) % 4))
    if doc.get("buffers"):
        doc["buffers"][0]["byteLength"] = len(binary)
        header = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode("utf-8")
        header += b" " * (-len(header) % 4)
    total = 28 + len(header) + len(binary)
    with path.open("wb") as stream:
        stream.write(struct.pack("<4sIII4s", _GLB_MAGIC, 2, total, len(header), _CHUNK_JSON))
        stream.write(header)
        stream.write(struct.pack("<I4s", len(binary), _CHUNK_BIN))
        stream.write(binary)
    return path


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _png_bytes(image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _load_scalar_map(path: Path):
    """Load grayscale or luminance height/depth map into float64 in [0, 1]."""
    import numpy as np
    from PIL import Image

    with Image.open(path) as img:
        mode = img.mode
        if mode == "L":
            arr = np.asarray(img, dtype=np.float64) / 255.0
        elif mode == "LA":
            arr = np.asarray(img.getchannel("L"), dtype=np.float64) / 255.0
        elif mode.startswith("I;16"):
            arr = np.asarray(img, dtype=np.float64) / 65535.0
        elif mode == "I":
            raw = np.asarray(img, dtype=np.float64)
            scale = 65535.0 if raw.max() > 255.0 else 255.0
            arr = np.clip(raw / scale, 0.0, 1.0)
        elif mode == "F":
            raw = np.asarray(img, dtype=np.float64)
            if not np.all(np.isfinite(raw)):
                raise ValueError(f"depth image {path.name} contains non-finite values")
            arr = np.clip(raw, 0.0, 1.0)
        else:
            rgb = np.asarray(img.convert("RGB"), dtype=np.float64) / 255.0
            arr = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    return np.clip(arr, 0.0, 1.0)


def _crop_proportional(img, bbox: tuple[int, int, int, int], src_size: tuple[int, int]):
    """Crop an auxiliary map (depth or normal) using normalized bounds of the source sprite."""
    x0, y0, x1, y1 = bbox
    sw, sh = src_size
    mw, mh = img.size
    if (mw, mh) == (sw, sh):
        return img.crop(bbox)
    mx0 = max(0, min(mw - 1, int(round(x0 * mw / sw))))
    my0 = max(0, min(mh - 1, int(round(y0 * mh / sh))))
    mx1 = max(mx0 + 1, min(mw, int(round(x1 * mw / sw))))
    my1 = max(my0 + 1, min(mh, int(round(y1 * mh / sh))))
    return img.crop((mx0, my0, mx1, my1))


def _exact_edt(mask):
    """Exact 2D Euclidean distance transform inside a binary mask using pure NumPy."""
    import numpy as np

    h, w = mask.shape
    padded = np.pad(mask.astype(bool), 1, mode="constant", constant_values=False)
    # Any outside pixel 8-adjacent to an inside pixel forms the exact Voronoi site set.
    adj = (
        padded[:-2, :-2] | padded[:-2, 1:-1] | padded[:-2, 2:]
        | padded[1:-1, :-2] | padded[1:-1, 2:]
        | padded[2:, :-2] | padded[2:, 1:-1] | padded[2:, 2:]
    )
    outer = np.zeros_like(padded)
    outer[1:-1, 1:-1] = (~padded[1:-1, 1:-1]) & adj
    # Border ring cells adjacent to interior foreground are also boundary sites.
    outer[0, 1:-1] = padded[1, 1:-1]
    outer[-1, 1:-1] = padded[-2, 1:-1]
    outer[1:-1, 0] = padded[1:-1, 1]
    outer[1:-1, -1] = padded[1:-1, -2]
    outer[0, 0] = padded[1, 1]
    outer[0, -1] = padded[1, -2]
    outer[-1, 0] = padded[-2, 1]
    outer[-1, -1] = padded[-2, -2]

    in_y, in_x = np.nonzero(padded)
    out_y, out_x = np.nonzero(outer)
    dist = np.zeros((h, w), dtype=np.float64)
    if len(in_y) == 0 or len(out_y) == 0:
        return dist

    in_pts = np.stack((in_y, in_x), axis=1).astype(np.float64)
    out_pts = np.stack((out_y, out_x), axis=1).astype(np.float64)
    min_d2 = np.empty(len(in_pts), dtype=np.float64)
    chunk = 256
    for start in range(0, len(in_pts), chunk):
        end = min(start + chunk, len(in_pts))
        diff = in_pts[start:end, None, :] - out_pts[None, :, :]
        min_d2[start:end] = np.min(np.sum(diff * diff, axis=2), axis=1)
    dist[in_y - 1, in_x - 1] = np.sqrt(min_d2)
    return dist


def _remove_pinches(grid):
    """Eliminate 2x2 diagonal checkerboards so every extruded boundary vertex has degree 2."""
    grid = grid.copy()
    gh, gw = grid.shape
    if gh < 2 or gw < 2:
        return grid
    changed = True
    while changed:
        changed = False
        for r in range(gh - 1):
            for c in range(gw - 1):
                a, b = grid[r, c], grid[r, c + 1]
                d, e = grid[r + 1, c], grid[r + 1, c + 1]
                if a and e and not b and not d:
                    grid[r + 1, c] = True
                    changed = True
                elif b and d and not a and not e:
                    grid[r + 1, c + 1] = True
                    changed = True
    return grid


def _compute_smooth_normals(positions, triangles):
    """Area-weighted smooth outward vertex normals."""
    import numpy as np

    normals = np.zeros_like(positions, dtype=np.float64)
    v0 = positions[triangles[:, 0]]
    v1 = positions[triangles[:, 1]]
    v2 = positions[triangles[:, 2]]
    face_n = np.cross(v1 - v0, v2 - v0)
    for k in range(3):
        np.add.at(normals, triangles[:, k], face_n)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    safe = np.where(lengths > 1e-12, lengths, 1.0)
    normals = normals / safe
    zero_mask = (lengths[:, 0] <= 1e-12)
    if zero_mask.any():
        normals[zero_mask] = [0.0, 0.0, 1.0]
    return normals.astype(np.float32)


def _outline_points(inside):
    """Middle of every pixel edge between inside and outside, as x, y in pixels."""
    import numpy as np

    pad = np.pad(inside, 1)
    y, x = np.nonzero(pad[1:-1, 1:] != pad[1:-1, :-1])
    v, u = np.nonzero(pad[1:, 1:-1] != pad[:-1, 1:-1])
    return np.concatenate((np.stack((x, y + .5), 1), np.stack((u + .5, v), 1))).astype(np.float64)


def _snap_to_outline(grid, inside, reach=.7):
    """Grid corners as x, y in cells, with those on the rim moved onto the outline of the sprite.

    A corner moves at most `reach` cells and never so far that a face turns over, so the hull stays closed.
    """
    import numpy as np

    gh, gw = grid.shape
    ch, cw = inside.shape
    yy, xx = np.mgrid[0:gh + 1, 0:gw + 1].astype(np.float64)
    corners = np.stack((xx, yy), axis=2)
    pad = np.pad(grid, 1).astype(int)
    around = pad[:-1, :-1] + pad[1:, :-1] + pad[:-1, 1:] + pad[1:, 1:]
    rows, cols = np.nonzero((around > 0) & (around < 4))
    outline = _outline_points(inside) * [gw / cw, gh / ch]
    move = np.zeros_like(corners)
    for r, c in zip(rows, cols):
        way = outline - (c, r)
        far = (way * way).sum(1)
        best = int(far.argmin())
        # Less than a pixel off means the corner already lies on the outline.
        if max(gw / cw, gh / ch) * .75 < math.sqrt(far[best]) <= reach:
            move[r, c] = way[best]
    r, c = np.nonzero(grid)
    ring = ((r, c), (r, c + 1), (r + 1, c + 1), (r + 1, c))
    for _ in range(8):
        at = [(corners + move)[i] for i in ring]
        bad = np.zeros(len(r), dtype=bool)
        for i in range(4):
            a, b = at[(i + 1) % 4] - at[i], at[(i + 3) % 4] - at[i]
            bad |= a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] < .06
        if not bad.any():
            # Reach the full height and width again, or the prop would float or shrink.
            spots = (corners + move)[around > 0]
            low, high = spots.min(0), spots.max(0)
            return (corners + move - low) / (high - low) * (gw, gh)
        for i in ring:
            move[i[0][bad], i[1][bad]] *= .5
    return corners


def _hull_triangle_count(grid) -> int:
    import numpy as np

    active = int(grid.sum())
    if active == 0:
        return 0
    padded = np.pad(grid, 1, mode="constant", constant_values=False)
    exposed = (
        (grid & ~padded[:-2, 1:-1]).sum()
        + (grid & ~padded[2:, 1:-1]).sum()
        + (grid & ~padded[1:-1, :-2]).sum()
        + (grid & ~padded[1:-1, 2:]).sum()
    )
    return active * 4 + int(exposed) * 2


def _build_hull_mesh(alpha_crop, depth_crop, world_w: float, height: float, thickness: float,
                     alpha_threshold: float, max_triangles: int):
    """Build a guaranteed watertight 2-manifold depth-extruded silhouette hull grounded at y=0."""
    import numpy as np
    from PIL import Image

    ch, cw = alpha_crop.shape
    alpha_img = Image.fromarray((np.clip(alpha_crop, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="L")

    def sample_grid(gw: int, gh: int):
        res = np.asarray(alpha_img.resize((gw, gh), Image.Resampling.BOX), dtype=np.float64) / 255.0
        grid = res >= (alpha_threshold * 0.85)
        # Preserve exact top (y=height) and every bottom-contact column (y=0) from the tight crop.
        top_cols = np.nonzero(alpha_crop[0, :] >= alpha_threshold)[0]
        if not grid[0].any():
            if len(top_cols):
                for col in top_cols:
                    grid[0, min(gw - 1, int(col * gw / cw))] = True
            else:
                grid[0, gw // 2] = True
        bot_cols = np.nonzero(alpha_crop[-1, :] >= alpha_threshold)[0]
        if len(bot_cols):
            for col in bot_cols:
                grid[gh - 1, min(gw - 1, int(col * gw / cw))] = True
        elif not grid[gh - 1].any():
            grid[gh - 1, gw // 2] = True
        # Preserve left and right silhouette extents when thin.
        if not grid[:, 0].any():
            rows = np.nonzero(alpha_crop[:, 0] >= alpha_threshold)[0]
            if len(rows):
                grid[min(gh - 1, int(rows[0] * gh / ch)), 0] = True
        if not grid[:, -1].any():
            rows = np.nonzero(alpha_crop[:, -1] >= alpha_threshold)[0]
            if len(rows):
                grid[min(gh - 1, int(rows[0] * gh / ch)), -1] = True
        return _remove_pinches(grid)

    aspect = cw / ch
    best_grid = None
    max_side = min(48, max(cw, ch))
    for long_side in range(max_side, 0, -1):
        if aspect >= 1.0:
            gw = max(1, long_side)
            gh = max(1, int(round(long_side / aspect)))
        else:
            gh = max(1, long_side)
            gw = max(1, int(round(long_side * aspect)))
        grid = sample_grid(gw, gh)
        if _hull_triangle_count(grid) <= max_triangles:
            best_grid = grid
            break

    if best_grid is None:
        best_grid = np.ones((1, 1), dtype=bool)
        if _hull_triangle_count(best_grid) > max_triangles:
            raise ValueError(f"Cannot build watertight hull within max_triangles={max_triangles}")

    grid = best_grid
    gh, gw = grid.shape
    edt = _exact_edt(grid)
    edt_norm = np.sqrt(edt / max(float(edt.max()), 1.0))

    if depth_crop is not None:
        depth_img = Image.fromarray(np.clip(depth_crop, 0.0, 1.0).astype(np.float32))      # float keeps all 16 bits
        d_grid = np.asarray(depth_img.resize((gw, gh), Image.Resampling.BILINEAR), dtype=np.float64)
        vals = d_grid[grid]
        lo, hi = float(np.percentile(vals, 2)), float(np.percentile(vals, 98))
        if hi - lo > 1e-4:
            d_norm = np.clip((d_grid - lo) / (hi - lo), 0.0, 1.0)
        else:
            d_norm = np.full_like(d_grid, 0.5)
        cell_relief = np.clip(0.85 * d_norm + 0.15 * edt_norm, 0.0, 1.0)
    else:
        cell_relief = edt_norm

    # Average adjacent active cells to each grid corner vertex (gh+1, gw+1).
    v_sum = np.zeros((gh + 1, gw + 1), dtype=np.float64)
    v_cnt = np.zeros((gh + 1, gw + 1), dtype=np.int32)
    for dr in (0, 1):
        for dc in (0, 1):
            v_sum[dr : dr + gh, dc : dc + gw] += np.where(grid, cell_relief, 0.0)
            v_cnt[dr : dr + gh, dc : dc + gw] += grid.astype(np.int32)

    active_verts = v_cnt > 0
    v_relief = np.where(active_verts, v_sum / np.maximum(v_cnt, 1), 0.0)

    half_max = thickness * 0.5
    half_min = min(half_max, max(half_max * 0.25, height * 0.004))
    hz = half_min + (half_max - half_min) * v_relief

    ys, xs = np.nonzero(active_verts)
    n_front = len(ys)
    front_idx = np.full((gh + 1, gw + 1), -1, dtype=np.int32)
    front_idx[ys, xs] = np.arange(n_front, dtype=np.int32)
    back_idx = front_idx + n_front

    outline = _snap_to_outline(grid, alpha_crop >= alpha_threshold)[ys, xs]
    u_coord = outline[:, 0] / gw
    v_coord = outline[:, 1] / gh
    x_coord = (u_coord - 0.5) * world_w
    y_coord = (1.0 - v_coord) * height
    z_coord = hz[ys, xs]

    front_pos = np.stack((x_coord, y_coord, z_coord), axis=1)
    back_pos = np.stack((x_coord, y_coord, -z_coord), axis=1)
    positions = np.concatenate((front_pos, back_pos), axis=0).astype(np.float32)

    uv_pair = np.stack((u_coord, v_coord), axis=1).astype(np.float32)
    uvs = np.concatenate((uv_pair, uv_pair), axis=0)

    tris = []
    for r in range(gh):
        for c in range(gw):
            if not grid[r, c]:
                continue
            tl_f = int(front_idx[r, c])
            tr_f = int(front_idx[r, c + 1])
            bl_f = int(front_idx[r + 1, c])
            br_f = int(front_idx[r + 1, c + 1])
            tl_b = int(back_idx[r, c])
            tr_b = int(back_idx[r, c + 1])
            bl_b = int(back_idx[r + 1, c])
            br_b = int(back_idx[r + 1, c + 1])

            # Front (+Z) and back (-Z) faces
            tris.append((bl_f, br_f, tr_f))
            tris.append((bl_f, tr_f, tl_f))
            tris.append((bl_b, tr_b, br_b))
            tris.append((bl_b, tl_b, tr_b))

            # Exposed boundary side walls (outward CCW)
            if r == 0 or not grid[r - 1, c]:  # top (+Y)
                tris.append((tl_f, tr_f, tr_b))
                tris.append((tl_f, tr_b, tl_b))
            if r == gh - 1 or not grid[r + 1, c]:  # bottom (-Y)
                tris.append((br_f, bl_f, bl_b))
                tris.append((br_f, bl_b, br_b))
            if c == gw - 1 or not grid[r, c + 1]:  # right (+X)
                tris.append((tr_f, br_f, br_b))
                tris.append((tr_f, br_b, tr_b))
            if c == 0 or not grid[r, c - 1]:  # left (-X)
                tris.append((bl_f, tl_f, tl_b))
                tris.append((bl_f, tl_b, bl_b))

    triangles = np.asarray(tris, dtype=np.uint32)
    normals = _compute_smooth_normals(positions.astype(np.float64), triangles)
    return positions, normals, uvs, triangles, {"grid": [gw, gh], "active_cells": int(grid.sum())}


def _build_crossed_mesh(world_w: float, height: float, cross_planes: int):
    """Build N crossed vertical quads grounded at y=0, centered on the Y axis."""
    import numpy as np

    positions = []
    normals = []
    uvs = []
    tris = []
    half_w = world_w * 0.5
    for k in range(cross_planes):
        angle = math.pi * k / cross_planes
        ca, sa = math.cos(angle), math.sin(angle)
        nx, nz = -sa, ca
        base = len(positions)
        positions.extend([
            (-half_w * ca, 0.0, -half_w * sa),
            (half_w * ca, 0.0, half_w * sa),
            (half_w * ca, height, half_w * sa),
            (-half_w * ca, height, -half_w * sa),
        ])
        normals.extend([(nx, 0.0, nz)] * 4)
        uvs.extend([(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])
        tris.extend([(base, base + 1, base + 2), (base, base + 2, base + 3)])

    return (
        np.asarray(positions, dtype=np.float32),
        np.asarray(normals, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(tris, dtype=np.uint32),
        {"planes": cross_planes},
    )


def _build_capsule_mesh(alpha_crop, height: float, segments: int, alpha_threshold: float, max_triangles: int):
    """Build a watertight fitted capsule grounded strictly at y=0..height."""
    import numpy as np

    ch, cw = alpha_crop.shape
    mask = alpha_crop >= alpha_threshold
    spans = []
    for r in range(ch):
        cols = np.nonzero(mask[r])[0]
        if len(cols):
            spans.append((cols[-1] - cols[0] + 1) / ch * height)
    fit_width = float(np.percentile(spans, 75)) if spans else height * (cw / ch)
    radius = min(max(fit_width * 0.5, height * 0.05), height * 0.48)

    segs = segments
    rings = max(4, segs // 2)
    while segs * 4 * rings > max_triangles and rings > 2:
        rings -= 1
    while segs * 4 * rings > max_triangles and segs > 6:
        segs -= 1
    if segs * 4 * rings > max_triangles:
        raise ValueError(f"Cannot build capsule within max_triangles={max_triangles}")

    positions = [(0.0, 0.0, 0.0)]
    normals = [(0.0, -1.0, 0.0)]
    uvs = [(0.5, 1.0)]

    ring_indices = []
    # Bottom hemisphere rings: k = 1..rings (phi from near -pi/2 to 0)
    for k in range(1, rings + 1):
        phi = -0.5 * math.pi + 0.5 * math.pi * k / rings
        y = radius + radius * math.sin(phi)
        rc = radius * math.cos(phi)
        ny = math.sin(phi)
        nr = math.cos(phi)
        v = 1.0 - y / height
        row = []
        for j in range(segs):
            theta = 2.0 * math.pi * j / segs
            ct, st = math.cos(theta), math.sin(theta)
            row.append(len(positions))
            positions.append((rc * ct, y, rc * st))
            normals.append((nr * ct, ny, nr * st))
            uvs.append((j / segs, v))
        ring_indices.append(row)

    # Top hemisphere rings: k = 0..rings-1 (phi from 0 to near +pi/2)
    for k in range(rings):
        phi = 0.5 * math.pi * k / rings
        y = (height - radius) + radius * math.sin(phi)
        rc = radius * math.cos(phi)
        ny = math.sin(phi)
        nr = math.cos(phi)
        v = 1.0 - y / height
        row = []
        for j in range(segs):
            theta = 2.0 * math.pi * j / segs
            ct, st = math.cos(theta), math.sin(theta)
            row.append(len(positions))
            positions.append((rc * ct, y, rc * st))
            normals.append((nr * ct, ny, nr * st))
            uvs.append((j / segs, v))
        ring_indices.append(row)

    pole_top = len(positions)
    positions.append((0.0, height, 0.0))
    normals.append((0.0, 1.0, 0.0))
    uvs.append((0.5, 0.0))

    tris = []
    first_ring = ring_indices[0]
    for j in range(segs):
        j1 = (j + 1) % segs
        tris.append((0, first_ring[j], first_ring[j1]))

    for r0, r1 in zip(ring_indices, ring_indices[1:]):
        for j in range(segs):
            j1 = (j + 1) % segs
            tris.append((r0[j], r1[j], r1[j1]))
            tris.append((r0[j], r1[j1], r0[j1]))

    last_ring = ring_indices[-1]
    for j in range(segs):
        j1 = (j + 1) % segs
        tris.append((pole_top, last_ring[j1], last_ring[j]))

    return (
        np.asarray(positions, dtype=np.float32),
        np.asarray(normals, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(tris, dtype=np.uint32),
        {"radius": round(radius, 6), "segments": segs, "rings": rings},
    )


def _pack_mesh_glb(
    out_path: Path,
    positions,
    normals,
    uvs,
    triangles,
    *,
    name: str,
    material: dict,
    node_extras: dict | None = None,
    tangents=None,
    images_png: list[tuple[str, bytes]] | None = None,
    filter_mode: str = "linear",
) -> Path:
    """Pack a single self-contained glTF 2.0 GLB."""
    import numpy as np

    binary = bytearray()
    views = []

    def append_view(data: bytes, target: int | None = None) -> int:
        while len(binary) % 4:
            binary.append(0)
        view = {"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)}
        if target is not None:
            view["target"] = target
        views.append(view)
        binary.extend(data)
        return len(views) - 1

    pos32 = np.asarray(positions, dtype="<f4")
    norm32 = np.asarray(normals, dtype="<f4")
    uv32 = np.asarray(uvs, dtype="<f4")
    flat_idx = np.asarray(triangles, dtype=np.uint32).reshape(-1)
    if int(pos32.shape[0]) <= 65535:
        idx_bytes = flat_idx.astype("<u2").tobytes()
        idx_comp = 5123
    else:
        idx_bytes = flat_idx.astype("<u4").tobytes()
        idx_comp = 5125

    pos_view = append_view(pos32.tobytes(), 34962)
    norm_view = append_view(norm32.tobytes(), 34962)
    uv_view = append_view(uv32.tobytes(), 34962)
    idx_view = append_view(idx_bytes, 34963)

    accessors = [
        {
            "bufferView": pos_view,
            "componentType": 5126,
            "count": int(pos32.shape[0]),
            "type": "VEC3",
            "min": [float(v) for v in pos32.min(axis=0)],
            "max": [float(v) for v in pos32.max(axis=0)],
        },
        {"bufferView": norm_view, "componentType": 5126, "count": int(norm32.shape[0]), "type": "VEC3"},
        {"bufferView": uv_view, "componentType": 5126, "count": int(uv32.shape[0]), "type": "VEC2"},
        {"bufferView": idx_view, "componentType": idx_comp, "count": int(flat_idx.size), "type": "SCALAR"},
    ]
    attrs = {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}
    if tangents is not None:
        tan32 = np.asarray(tangents, dtype="<f4")
        tan_view = append_view(tan32.tobytes(), 34962)
        attrs["TANGENT"] = len(accessors)
        accessors.append(
            {"bufferView": tan_view, "componentType": 5126, "count": int(tan32.shape[0]), "type": "VEC4"}
        )

    gl_images = []
    gl_textures = []
    gl_samplers = []
    if images_png:
        filt = 9728 if filter_mode == "nearest" else 9729
        gl_samplers.append({"magFilter": filt, "minFilter": filt, "wrapS": 33071, "wrapT": 33071})
        for img_idx, (img_name, raw_png) in enumerate(images_png):
            bv = append_view(raw_png)
            gl_images.append({"bufferView": bv, "mimeType": "image/png", "name": img_name})
            gl_textures.append({"sampler": 0, "source": img_idx})

    node = {"name": name, "mesh": 0}
    if node_extras:
        node["extras"] = node_extras

    doc = {
        "asset": {"version": "2.0", "generator": "artpipe/shadowproxy"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [node],
        "meshes": [{"name": name, "primitives": [{"attributes": attrs, "indices": 3, "material": 0}]}],
        "materials": [material],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(binary)}],
    }
    if gl_images:
        doc["images"] = gl_images
        doc["textures"] = gl_textures
        doc["samplers"] = gl_samplers

    return _write_glb(out_path, doc, binary)


def _standing(alpha_crop):
    """Where the lowest eighth of the sprite touches the ground: middle and half width, with the picture from -1 to 1."""
    import numpy as np

    ch, cw = alpha_crop.shape
    columns = np.nonzero((alpha_crop[-max(1, math.ceil(ch / 8)):] >= .5).any(axis=0))[0]
    if not len(columns):
        return 0., 1.
    left, right = columns[0] / cw * 2 - 1, (columns[-1] + 1) / cw * 2 - 1
    # The body above darkens the ground too, so a thin foot still gets a third of the width.
    reach = min(1., max((right - left) / 2 * 1.15, 1 / 3))
    middle = float(np.clip((left + right) / 2, reach - 1, 1 - reach))
    return middle, reach


def build_contact_decal(
    alpha_crop,
    depth_crop,
    out_path: Path,
    *,
    mode: str,
    size: int,
    softness: float,
    opacity: float,
    scale: float,
    world_w: float,
    thickness: float,
) -> dict:
    """Generate a soft-falloff RGBA contact-shadow decal PNG with zero border clipping."""
    import numpy as np
    from PIL import Image, ImageFilter

    yy, xx = np.mgrid[0:size, 0:size]
    nx = (xx + 0.5) / size * 2.0 - 1.0
    ny = (yy + 0.5) / size * 2.0 - 1.0
    foot = _standing(alpha_crop)

    if mode == "radial":
        # Smoothstep + power penumbra strictly reaching 0 before the outer border.
        r_outer = 0.88
        r_inner = max(0.04, 0.52 * (1.0 - 0.85 * softness))
        # The shadow lies where the sprite stands, not under the middle of its picture.
        middle, reach = foot
        r = np.hypot(nx - middle, ny) / reach
        t = np.clip((r - r_inner) / max(r_outer - r_inner, 1e-4), 0.0, 1.0)
        smooth = 1.0 - (3.0 * t * t - 2.0 * t * t * t)
        field = np.power(np.clip(smooth, 0.0, 1.0), 1.15 + 0.85 * softness)
    else:
        # Alpha-projected ground footprint combining foot contact and overhead silhouette density.
        ch, cw = alpha_crop.shape
        wy = np.linspace(0.35, 1.0, ch)[:, None]
        weighted = alpha_crop * wy
        bot_band = max(1, int(math.ceil(ch * 0.25)))
        foot_profile = alpha_crop[-bot_band:, :].max(axis=0)
        body_profile = weighted.mean(axis=0)
        profile_x = np.clip(0.75 * foot_profile + 0.25 * body_profile, 0.0, 1.0)

        # Optional depth thickness modulation along X.
        if depth_crop is not None:
            d_prof = depth_crop[-bot_band:, :].mean(axis=0)
            d_lo, d_hi = float(d_prof.min()), float(d_prof.max())
            if d_hi - d_lo > 1e-4:
                d_norm = 0.7 + 0.3 * (d_prof - d_lo) / (d_hi - d_lo)
            else:
                d_norm = np.ones_like(d_prof)
        else:
            d_norm = np.ones(cw, dtype=np.float64)

        rx = 0.72
        rz_base = min(0.72, max(0.28, (thickness / max(world_w, 1e-4)) * 0.72))
        sample_u = (nx[0] / rx + 1.0) * 0.5 * (cw - 1)
        valid_x = (nx[0] >= -rx) & (nx[0] <= rx)
        idx_x = np.clip(sample_u, 0.0, max(cw - 1, 0))
        i0 = np.floor(idx_x).astype(np.int32)
        i1 = np.minimum(i0 + 1, cw - 1)
        frac = idx_x - i0
        px = np.where(valid_x, profile_x[i0] * (1.0 - frac) + profile_x[i1] * frac, 0.0)
        dz = np.where(valid_x, d_norm[i0] * (1.0 - frac) + d_norm[i1] * frac, 0.0)

        rz_col = np.maximum(rz_base * dz * np.sqrt(np.clip(px, 0.0, 1.0)), 1e-4)
        z_norm = np.abs(ny) / rz_col[None, :]
        z_env = np.clip(1.0 - z_norm * z_norm, 0.0, 1.0)
        raw = px[None, :] * np.sqrt(z_env)

        blur_px = max(1.5, size * (0.018 + 0.095 * softness))
        raw_img = Image.fromarray((np.clip(raw, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="L")
        blurred = np.asarray(raw_img.filter(ImageFilter.GaussianBlur(radius=blur_px)), dtype=np.float64) / 255.0
        peak = float(blurred.max())
        if peak > 1e-6:
            blurred = blurred / peak
        # Smooth outer fade so alpha is strictly 0 at canvas borders.
        border_t = np.clip((np.maximum(np.abs(nx), np.abs(ny)) - 0.80) / 0.16, 0.0, 1.0)
        border_mask = 1.0 - (3.0 * border_t * border_t - 2.0 * border_t * border_t * border_t)
        field = blurred * border_mask

    # Guarantee zero alpha on the 1px outer frame to prevent texture clamp/clipping artifacts.
    field[0, :] = 0.0
    field[-1, :] = 0.0
    field[:, 0] = 0.0
    field[:, -1] = 0.0

    alpha_u8 = np.clip(np.round(field * opacity * 255.0), 0, 255).astype(np.uint8)
    if int(alpha_u8.max()) == 0:
        raise ValueError("Contact shadow decal produced an empty alpha channel")

    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[:, :, 3] = alpha_u8
    Image.fromarray(rgba, mode="RGBA").save(out_path)

    decal_world_x = round(world_w * scale, 6)
    decal_world_z = round(max(thickness, world_w * 0.45) * scale, 6)
    return {
        "file": out_path.name,
        "mode": mode,
        "size": [size, size],
        "softness": softness,
        "opacity": opacity,
        "scale": scale,
        "stands_at": [round(foot[0] * world_w / 2, 6), round(foot[1] * world_w, 6)],
        "world_extents": [decal_world_x, 0.2, decal_world_z],
        "max_alpha": int(alpha_u8.max()),
        "nonzero_fraction": round(float((alpha_u8 > 0).mean()), 6),
    }


def build_lit_card_glb(
    rgba_crop,
    normal_crop,
    out_path: Path,
    *,
    world_w: float,
    height: float,
    alpha_cutoff: float,
    roughness: float,
    filter_mode: str,
) -> dict:
    """Emit a grounded lit glTF 2.0 MASK-mode sprite card with optional embedded normalTexture."""
    import numpy as np

    half_w = world_w * 0.5
    positions = np.asarray(
        [
            (-half_w, 0.0, 0.0),
            (half_w, 0.0, 0.0),
            (half_w, height, 0.0),
            (-half_w, height, 0.0),
        ],
        dtype=np.float32,
    )
    normals = np.asarray([(0.0, 0.0, 1.0)] * 4, dtype=np.float32)
    tangents = np.asarray([(1.0, 0.0, 0.0, 1.0)] * 4, dtype=np.float32)
    uvs = np.asarray([(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)], dtype=np.float32)
    triangles = np.asarray([(0, 1, 2), (0, 2, 3)], dtype=np.uint32)

    images_png = [("albedo", _png_bytes(rgba_crop))]
    material = {
        "name": "LitCardMask",
        "doubleSided": True,
        "alphaMode": "MASK",
        "alphaCutoff": alpha_cutoff,
        "pbrMetallicRoughness": {
            "baseColorTexture": {"index": 0},
            "metallicFactor": 0.0,
            "roughnessFactor": roughness,
        },
        "extras": {
            "artpipe_role": "visual_card",
            "cast_shadow": "off",
        },
    }
    has_normal = normal_crop is not None
    if has_normal:
        images_png.append(("normal", _png_bytes(normal_crop.convert("RGB"))))
        material["normalTexture"] = {"index": 1, "scale": 1.0}

    _pack_mesh_glb(
        out_path,
        positions,
        normals,
        uvs,
        triangles,
        name="LitCard",
        material=material,
        node_extras=material["extras"],
        tangents=tangents,
        images_png=images_png,
        filter_mode=filter_mode,
    )
    return {
        "file": out_path.name,
        "alpha_mode": "MASK",
        "alpha_cutoff": alpha_cutoff,
        "roughness": roughness,
        "filter": filter_mode,
        "has_normal_texture": has_normal,
    }


def upgrade_diorama_glb(
    src_glb: Path,
    out_glb: Path,
    *,
    normal_paths: list[Path | None],
    fallback_normal: Path | None = None,
    alpha_cutoff: float = 0.5,
    roughness: float = 0.85,
    filter_mode: str = "linear",
) -> dict:
    """Upgrade an existing diorama/parallax GLB from unlit BLEND cards to lit MASK cards with normals."""
    import copy
    import glbcheck
    import numpy as np
    from PIL import Image

    doc, bin_bytes, _ = glbcheck._parse_glb_container(src_glb)
    doc = copy.deepcopy(doc)
    binary = bytearray(bin_bytes or b"")
    views = doc.setdefault("bufferViews", [])
    images = doc.setdefault("images", [])
    textures = doc.setdefault("textures", [])
    samplers = doc.setdefault("samplers", [])
    materials = doc.setdefault("materials", [])
    accessors = doc.setdefault("accessors", [])

    filt = 9728 if filter_mode == "nearest" else 9729
    if not samplers:
        samplers.append({"magFilter": filt, "minFilter": filt, "wrapS": 33071, "wrapT": 33071})
    else:
        for samp in samplers:
            if isinstance(samp, dict):
                samp["magFilter"] = filt
                samp["minFilter"] = filt

    for tex in textures:
        if isinstance(tex, dict) and "sampler" not in tex:
            tex["sampler"] = 0

    def append_view(data: bytes, target: int | None = None) -> int:
        while len(binary) % 4:
            binary.append(0)
        view = {"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)}
        if target is not None:
            view["target"] = target
        views.append(view)
        binary.extend(data)
        return len(views) - 1

    def image_has_transparency(tex_index: int) -> bool:
        if not (0 <= tex_index < len(textures)):
            return False
        src_idx = textures[tex_index].get("source")
        if src_idx is None or not (0 <= src_idx < len(images)):
            return False
        bv_idx = images[src_idx].get("bufferView")
        if bv_idx is None or not (0 <= bv_idx < len(views)):
            return False
        bv = views[bv_idx]
        start = bv.get("byteOffset", 0)
        raw = bytes(binary[start : start + bv["byteLength"]])
        with Image.open(io.BytesIO(raw)) as im:
            return im.convert("RGBA").getchannel("A").getextrema()[0] < 255

    upgraded_materials = 0
    normals_embedded = 0
    normal_cache: dict[Path, int] = {}

    for m_idx, mat in enumerate(materials):
        if not isinstance(mat, dict):
            continue
        exts = mat.get("extensions")
        if isinstance(exts, dict) and "KHR_materials_unlit" in exts:
            del exts["KHR_materials_unlit"]
            if not exts:
                del mat["extensions"]

        pbr = mat.setdefault("pbrMetallicRoughness", {})
        pbr["metallicFactor"] = 0.0
        pbr["roughnessFactor"] = roughness
        mat["doubleSided"] = True

        base_tex = pbr.get("baseColorTexture")
        is_transparent = mat.get("alphaMode") == "BLEND" or (
            isinstance(base_tex, dict)
            and isinstance(base_tex.get("index"), int)
            and image_has_transparency(base_tex["index"])
        )
        if is_transparent:
            mat["alphaMode"] = "MASK"
            mat["alphaCutoff"] = alpha_cutoff
        upgraded_materials += 1

        chosen_normal = None
        if m_idx < len(normal_paths) and normal_paths[m_idx] is not None:
            chosen_normal = normal_paths[m_idx]
        elif fallback_normal is not None:
            chosen_normal = fallback_normal

        if chosen_normal is not None:
            if chosen_normal not in normal_cache:
                with Image.open(chosen_normal) as n_im:
                    n_bytes = _png_bytes(n_im.convert("RGB"))
                bv = append_view(n_bytes)
                img_idx = len(images)
                images.append({"bufferView": bv, "mimeType": "image/png", "name": f"normal_{m_idx:02d}"})
                tex_idx = len(textures)
                textures.append({"sampler": 0, "source": img_idx})
                normal_cache[chosen_normal] = tex_idx
            mat["normalTexture"] = {"index": normal_cache[chosen_normal], "scale": 1.0}
            normals_embedded += 1

    # Ensure primitives referencing normal-mapped materials include TANGENT attributes.
    normal_mat_indices = {i for i, m in enumerate(materials) if isinstance(m, dict) and "normalTexture" in m}
    tangent_acc_by_count: dict[int, int] = {}
    for mesh in doc.get("meshes", []):
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if prim.get("material") in normal_mat_indices and "TANGENT" not in attrs and "POSITION" in attrs:
                v_count = accessors[attrs["POSITION"]]["count"]
                if v_count not in tangent_acc_by_count:
                    tan_arr = np.tile(np.array([1.0, 0.0, 0.0, 1.0], dtype="<f4"), (v_count, 1))
                    tv = append_view(tan_arr.tobytes(), 34962)
                    tangent_acc_by_count[v_count] = len(accessors)
                    accessors.append(
                        {"bufferView": tv, "componentType": 5126, "count": v_count, "type": "VEC4"}
                    )
                attrs["TANGENT"] = tangent_acc_by_count[v_count]

    still_unlit = any(
        isinstance(m, dict) and isinstance(m.get("extensions"), dict) and "KHR_materials_unlit" in m["extensions"]
        for m in materials
    )
    if not still_unlit:
        for ext_key in ("extensionsUsed", "extensionsRequired"):
            if ext_key in doc and isinstance(doc[ext_key], list):
                doc[ext_key] = [e for e in doc[ext_key] if e != "KHR_materials_unlit"]
                if not doc[ext_key]:
                    del doc[ext_key]

    if not doc.get("buffers"):
        doc["buffers"] = [{"byteLength": len(binary)}]
    doc.setdefault("asset", {})["generator"] = "artpipe/shadowproxy"

    _write_glb(out_glb, doc, binary)
    report = glbcheck.inspect_glb(out_glb)
    return {
        "file": out_glb.name,
        "upgraded_materials": upgraded_materials,
        "normals_embedded": normals_embedded,
        "alpha_modes": report["materials"]["alpha_modes"],
        "unlit": report["materials"]["unlit"],
        "triangles": report["geometry"]["triangles"],
    }


def shadowproxy(job: dict, dest: Path, resolve, render) -> Path:
    """Artpipe step kind 'shadowproxy': generate shadow proxy GLB, contact decal, and lit MASK cards."""
    import glbcheck
    import numpy as np
    from PIL import Image

    del render
    cfg = _parse(job)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    src_path = resolve(job["input"])
    with Image.open(src_path) as im:
        rgba = depth_map.eight_bit(im).convert("RGBA")
        src_w, src_h = rgba.size
        alpha_full = np.asarray(rgba.getchannel("A"), dtype=np.float64) / 255.0

    opaque = alpha_full >= cfg["alpha_threshold"]
    if not opaque.any():
        raise ValueError("input sprite has no opaque pixels above alpha_threshold")

    warnings = []
    if opaque.all():
        warnings.append("The input has no transparent pixels, so its shadow is a plain rectangle. Cut the subject out first (`cutout`).")
    ys, xs = np.nonzero(opaque)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bbox = (x0, y0, x1, y1)
    rgba_crop = rgba.crop(bbox)
    alpha_crop = alpha_full[y0:y1, x0:x1]
    crop_w, crop_h = x1 - x0, y1 - y0
    world_h = cfg["height"]
    world_w = world_h * (crop_w / crop_h)

    depth_crop = None
    if job.get("depth"):
        depth_path = resolve(job["depth"])
        depth_arr = _load_scalar_map(depth_path)
        dh, dw = depth_arr.shape
        if (dw, dh) == (src_w, src_h):
            depth_crop = depth_arr[y0:y1, x0:x1]
        else:
            d_img = Image.fromarray(depth_arr.astype(np.float32))
            depth_crop = np.asarray(_crop_proportional(d_img, bbox, (src_w, src_h)), dtype=np.float64)

    normal_path = resolve(job["normal"]) if job.get("normal") else None
    normal_crop = None
    if normal_path is not None:
        with Image.open(normal_path) as n_im:
            normal_crop = _crop_proportional(n_im.convert("RGB"), bbox, (src_w, src_h))

    proxy_extras = {
        "artpipe_role": "shadow_proxy",
        "proxy_mode": cfg["proxy"],
        "cast_shadow": "shadows_only",
    }

    proxy_path = dest / "proxy.glb"
    if cfg["proxy"] == "crossed":
        pos, nrm, uvs, tris, shape_meta = _build_crossed_mesh(world_w, world_h, cfg["cross_planes"])
        mat = {
            "name": "ShadowProxyCrossed",
            "doubleSided": True,
            "alphaMode": "MASK",
            "alphaCutoff": cfg["alpha_threshold"],
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0,
            },
            "extras": proxy_extras,
        }
        _pack_mesh_glb(
            proxy_path,
            pos,
            nrm,
            uvs,
            tris,
            name="ShadowProxyCrossed",
            material=mat,
            node_extras=proxy_extras,
            images_png=[("sprite_alpha", _png_bytes(rgba_crop))],
            filter_mode=cfg["filter"],
        )
    elif cfg["proxy"] == "hull":
        pos, nrm, uvs, tris, shape_meta = _build_hull_mesh(
            alpha_crop,
            depth_crop,
            world_w,
            world_h,
            cfg["thickness"],
            cfg["alpha_threshold"],
            cfg["max_triangles"],
        )
        mat = {
            "name": "ShadowProxyHull",
            "doubleSided": False,
            "alphaMode": "OPAQUE",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.15, 0.15, 0.15, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0,
            },
            "extras": proxy_extras,
        }
        _pack_mesh_glb(
            proxy_path,
            pos,
            nrm,
            uvs,
            tris,
            name="ShadowProxyHull",
            material=mat,
            node_extras=proxy_extras,
        )
    else:
        pos, nrm, uvs, tris, shape_meta = _build_capsule_mesh(
            alpha_crop,
            world_h,
            cfg["capsule_segments"],
            cfg["alpha_threshold"],
            cfg["max_triangles"],
        )
        mat = {
            "name": "ShadowProxyCapsule",
            "doubleSided": False,
            "alphaMode": "OPAQUE",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.15, 0.15, 0.15, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0,
            },
            "extras": proxy_extras,
        }
        _pack_mesh_glb(
            proxy_path,
            pos,
            nrm,
            uvs,
            tris,
            name="ShadowProxyCapsule",
            material=mat,
            node_extras=proxy_extras,
        )

    proxy_report = glbcheck.inspect_glb(proxy_path, max_triangles=cfg["max_triangles"])

    decal_info = build_contact_decal(
        alpha_crop,
        depth_crop,
        dest / "contact_shadow.png",
        mode=cfg["decal_mode"],
        size=cfg["decal_size"],
        softness=cfg["decal_softness"],
        opacity=cfg["decal_opacity"],
        scale=cfg["decal_scale"],
        world_w=world_w,
        thickness=cfg["thickness"],
    )

    card_info = None
    if cfg["lit_card"]:
        card_path = dest / "card.glb"
        card_info = build_lit_card_glb(
            rgba_crop,
            normal_crop,
            card_path,
            world_w=world_w,
            height=world_h,
            alpha_cutoff=cfg["alpha_cutoff"],
            roughness=cfg["roughness"],
            filter_mode=cfg["filter"],
        )
        glbcheck.inspect_glb(card_path)

    diorama_info = None
    if job.get("diorama"):
        diorama_src = resolve(job["diorama"])
        normal_list = [resolve(p) if p is not None else None for p in job.get("normals", [])]
        diorama_info = upgrade_diorama_glb(
            diorama_src,
            dest / "diorama_lit.glb",
            normal_paths=normal_list,
            fallback_normal=normal_path,
            alpha_cutoff=cfg["alpha_cutoff"],
            roughness=cfg["roughness"],
            filter_mode=cfg["filter"],
        )

    meta = {
        "proxy": {
            "file": proxy_path.name,
            "mode": cfg["proxy"],
            "depth_source": "map" if depth_crop is not None else "alpha_edt",
            "triangles": proxy_report["geometry"]["triangles"],
            "vertices": proxy_report["geometry"]["vertices"],
            "topology": proxy_report["geometry"]["topology"],
            "bounds": proxy_report["bounds"],
            "pivot": [0.0, 0.0, 0.0],
            "shape": shape_meta,
            "cast_shadow": "shadows_only",
        },
        "source": {
            "size": [src_w, src_h],
            "opaque_bbox": list(bbox),
            "world_size": [round(world_w, 6), round(world_h, 6)],
        },
        "contact_shadow": decal_info,
        "lit_card": card_info,
        "diorama_upgrade": diorama_info,
        "warnings": warnings,
    }
    _write_json(dest / "shadowproxy.json", meta)
    return proxy_path

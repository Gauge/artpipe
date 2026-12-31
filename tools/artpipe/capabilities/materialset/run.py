"""Procedural tileable PBR maps, trim sheets and decal atlases reusing visual.tile and normalmap."""

import json
import math
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageDraw

import normalmap
import visual
from . import parts


def _hex_rgb(code):
    code = code.lstrip("#")
    return np.array([int(code[0:2], 16), int(code[2:4], 16), int(code[4:6], 16)], dtype=np.float64) / 255.0


def _periodic_value_noise(size, period, rng):
    p = max(2, int(period))
    grid = rng.random((p, p), dtype=np.float64)
    coords = np.linspace(0.0, p, size, endpoint=False)
    i0 = np.floor(coords).astype(np.int64) % p
    i1 = (i0 + 1) % p
    f = coords - np.floor(coords)
    u = f * f * (3.0 - 2.0 * f)
    c00 = grid[np.ix_(i0, i0)]
    c10 = grid[np.ix_(i0, i1)]
    c01 = grid[np.ix_(i1, i0)]
    c11 = grid[np.ix_(i1, i1)]
    top = c00 + (c10 - c00) * u[None, :]
    bot = c01 + (c11 - c01) * u[None, :]
    return top + (bot - top) * u[:, None]


def _periodic_fbm(size, base_freq, octaves, rng):
    acc = np.zeros((size, size), dtype=np.float64)
    amp = 1.0
    total = 0.0
    freq = max(2, int(base_freq))
    for _ in range(octaves):
        acc += _periodic_value_noise(size, freq, rng) * amp
        total += amp
        amp *= 0.5
        freq = min(size // 2, max(freq + 1, freq * 2))
    return acc / max(total, 1e-8)


def _box_blur(arr, radius, wrap_x=True, wrap_y=True):
    """Separable box blur supporting independent periodic/clamp axes."""
    if radius <= 0:
        return arr.copy()
    k = 2 * radius + 1
    out = arr.astype(np.float64, copy=True)
    # Horizontal
    px = np.pad(out, ((0, 0), (radius, radius)), mode="wrap" if wrap_x else "edge")
    cs = np.cumsum(np.pad(px, ((0, 0), (1, 0))), axis=1)
    out = (cs[:, k:] - cs[:, :-k]) / k
    # Vertical
    py = np.pad(out, ((radius, radius), (0, 0)), mode="wrap" if wrap_y else "edge")
    cs = np.cumsum(np.pad(py, ((1, 0), (0, 0))), axis=0)
    out = (cs[k:, :] - cs[:-k, :]) / k
    return out


def _cavity_ao(height, wrap_x=True, wrap_y=True):
    """Multi-radius height cavity ambient occlusion in [0, 1]."""
    ao = np.ones_like(height, dtype=np.float64)
    for r, weight in ((2, 0.35), (6, 0.40), (14, 0.25)):
        local_mean = _box_blur(height, r, wrap_x=wrap_x, wrap_y=wrap_y)
        cavity = np.clip(local_mean - height, 0.0, 1.0)
        ao -= cavity * weight * 2.2
    return np.clip(ao, 0.12, 1.0)


def _pattern_fields(pattern, size, scale, rng):
    """Return periodic (height, accent_mask, variation) in [0, 1]."""
    u = np.linspace(0.0, 1.0, size, endpoint=False)[None, :]
    v = np.linspace(0.0, 1.0, size, endpoint=False)[:, None]
    micro = _periodic_fbm(size, max(4, scale * 2), 4, rng)

    if pattern == "noise":
        h = _periodic_fbm(size, max(2, scale), 5, rng)
        accent = np.clip((0.5 - h) * 2.0, 0.0, 1.0)
        return np.clip(h, 0.0, 1.0), accent, micro

    if pattern == "bricks":
        rows = max(2, scale * 2)
        cols = max(2, scale)
        row_f = v * rows
        row_i = np.floor(row_f).astype(np.int64) % rows
        row_l = row_f - np.floor(row_f)
        col_f = u * cols + 0.5 * (row_i % 2)
        col_i = np.floor(col_f).astype(np.int64) % cols
        col_l = col_f - np.floor(col_f)

        mortar_y = 0.09
        mortar_x = 0.05
        dy = np.minimum(row_l, 1.0 - row_l)
        dx = np.minimum(col_l, 1.0 - col_l)
        bevel_y = np.clip((dy - mortar_y) / 0.07, 0.0, 1.0)
        bevel_x = np.clip((dx - mortar_x) / 0.05, 0.0, 1.0)
        brick = np.minimum(bevel_x, bevel_y)
        cell_var = rng.random((rows, cols))[row_i, col_i]
        height = np.clip(0.18 + 0.68 * brick + 0.14 * (micro - 0.5) + 0.08 * (cell_var - 0.5) * brick, 0.0, 1.0)
        return height, 1.0 - brick, cell_var

    if pattern == "tiles":
        n = max(2, scale)
        uf = u * n
        vf = v * n
        ui = np.floor(uf).astype(np.int64) % n
        vi = np.floor(vf).astype(np.int64) % n
        ul = uf - np.floor(uf)
        vl = vf - np.floor(vf)
        grout = 0.055
        bx = np.clip((np.minimum(ul, 1.0 - ul) - grout) / 0.05, 0.0, 1.0)
        by = np.clip((np.minimum(vl, 1.0 - vl) - grout) / 0.05, 0.0, 1.0)
        tile = np.minimum(bx, by)
        cell_var = rng.random((n, n))[vi, ui]
        height = np.clip(0.15 + 0.72 * tile + 0.10 * (micro - 0.5) + 0.06 * (cell_var - 0.5) * tile, 0.0, 1.0)
        return height, 1.0 - tile, cell_var

    if pattern == "planks":
        rows = max(6, scale * 2)        # a board is at least six times as long as wide, or it looks like a brick
        cols = max(1, rows // 8)
        rf = v * rows
        ri = np.floor(rf).astype(np.int64) % rows
        rl = rf - np.floor(rf)
        shift = (ri * 0.37) % 1.0
        cf = u * cols + shift
        ci = np.floor(cf).astype(np.int64) % cols
        cl = cf - np.floor(cf)
        gap_y = np.clip((np.minimum(rl, 1.0 - rl) - 0.05) / 0.05, 0.0, 1.0)
        gap_x = np.clip((np.minimum(cl, 1.0 - cl) * rows / cols - 0.05) / 0.05, 0.0, 1.0)      # as narrow as gap_y
        plank = np.minimum(gap_x, gap_y)
        grain = 0.5 + 0.5 * np.sin((v * rows * 10.0 + micro * 4.0) * 2.0 * math.pi)
        cell_var = rng.random((rows, cols))[ri, ci]
        height = np.clip(0.15 + 0.65 * plank + 0.12 * grain * plank + 0.08 * (cell_var - 0.5), 0.0, 1.0)
        return height, 1.0 - plank, 0.5 * cell_var + 0.5 * grain

    if pattern == "hex":
        # Periodic tiled hexagonal grid via dual-shifted Voronoi centers
        n = max(2, scale)
        rows = n + n % 2  # every other row is shifted, so only an even number of rows meets itself at the edge
        pts = []
        for j in range(rows):
            for i in range(n):
                pts.append(((i + 0.5 * (j % 2)) / n, (j + 0.5) / rows))
        pts = np.asarray(pts, dtype=np.float64)
        gx, gy = np.meshgrid(u.ravel(), v.ravel())
        d1 = np.full((size, size), 1e9, dtype=np.float64)
        d2 = np.full((size, size), 1e9, dtype=np.float64)
        nearest = np.zeros((size, size), dtype=np.int64)
        for idx, (px, py) in enumerate(pts):
            dx = np.abs(gx - px)
            dx = np.minimum(dx, 1.0 - dx)
            dy = np.abs(gy - py)
            dy = np.minimum(dy, 1.0 - dy)
            d = np.hypot(dx, dy)
            closer = d < d1
            d2 = np.where(closer, d1, np.minimum(d2, d))
            d1 = np.where(closer, d, d1)
            nearest = np.where(closer, idx, nearest)
        edge = np.clip((d2 - d1) * n * 4.5, 0.0, 1.0)
        cell_var = rng.random(len(pts))[nearest]
        height = np.clip(0.15 + 0.72 * edge + 0.10 * (micro - 0.5), 0.0, 1.0)
        return height, 1.0 - edge, cell_var

    if pattern == "voronoi":
        count = max(4, scale * scale)
        pts = rng.random((count, 2))
        gx, gy = np.meshgrid(u.ravel(), v.ravel())
        d1 = np.full((size, size), 1e9, dtype=np.float64)
        nearest = np.zeros((size, size), dtype=np.int64)
        near_x, near_y = np.zeros((size, size)), np.zeros((size, size))

        def offsets(px, py):
            """From each texel to the closest repeat of a point."""
            return (px - gx + 0.5) % 1.0 - 0.5, (py - gy + 0.5) % 1.0 - 0.5

        for idx, point in enumerate(pts):
            dx, dy = offsets(*point)
            d = np.hypot(dx, dy)
            closer = d < d1
            d1, nearest = np.where(closer, d, d1), np.where(closer, idx, nearest)
            near_x, near_y = np.where(closer, dx, near_x), np.where(closer, dy, near_y)
        # Distance to the border line itself. The difference of the two distances stays near zero across
        # a whole stone when two points lie close together, which drew streaks.
        border = np.full((size, size), 1e9, dtype=np.float64)
        for idx, point in enumerate(pts):
            dx, dy = offsets(*point)
            ax, ay = dx - near_x, dy - near_y
            line = ((dx + near_x) * ax + (dy + near_y) * ay) / (2.0 * np.maximum(np.hypot(ax, ay), 1e-9))
            border = np.where(nearest == idx, border, np.minimum(border, line))
        crack = np.clip(border * scale * 10.0, 0.0, 1.0)
        cell_var = rng.random(count)[nearest]
        height = np.clip(0.12 + 0.72 * crack + 0.12 * (micro - 0.5) + 0.06 * (cell_var - 0.5), 0.0, 1.0)
        return height, 1.0 - crack, cell_var

    # stripes
    wave = 0.5 + 0.5 * np.sin((u * scale) * 2.0 * math.pi)
    groove = np.clip((wave - 0.15) / 0.7, 0.0, 1.0)
    height = np.clip(0.2 + 0.68 * groove + 0.10 * (micro - 0.5), 0.0, 1.0)
    return height, np.broadcast_to(1.0 - groove, height.shape), micro


def _uv_rect(x, y, w, h, size, uv_origin):
    u0 = x / size
    u1 = (x + w) / size
    if uv_origin == "bottom-left":
        v0 = 1.0 - (y + h) / size
        v1 = 1.0 - y / size
    else:
        v0 = y / size
        v1 = (y + h) / size
    return [round(u0, 6), round(v0, 6), round(u1, 6), round(v1, 6)]


def _seam_delta(rgb_u8, wrap_u=True, wrap_v=True, periodic=False):
    """Mean step across the repeated border via canonical `transform.seam_metrics`."""
    import transform

    m = transform.seam_metrics(rgb_u8)
    deltas = []
    if wrap_u:
        deltas.append(max(0.0, m["h_seam"] - (m["h_max_interior"] if periodic else 0.0)))
    if wrap_v:
        deltas.append(max(0.0, m["v_seam"] - (m["v_max_interior"] if periodic else 0.0)))
    return round(max(deltas) if deltas else 0.0, 6)


def _dilate_rgb_by_alpha(rgb, alpha, passes=6):
    """Bleed foreground RGB outward into transparent pixels to prevent mipmap halos."""
    out, mask = rgb.copy(), alpha > 0.05
    for _ in range(passes):
        if mask.all():
            break
        acc, cnt = np.zeros_like(out), np.zeros(mask.shape, dtype=np.float64)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sh_m = np.roll(np.roll(mask, dy, axis=0), dx, axis=1)
            acc += np.roll(np.roll(out, dy, axis=0), dx, axis=1) * sh_m[:, :, None]
            cnt += sh_m
        fill = (~mask) & (cnt > 0)
        if not fill.any():
            break
        out[fill] = acc[fill] / cnt[fill, None]
        mask |= fill
    return out


def _generate_pbr(step, dest, resolve, rng, details):
    size = int(step["size"])
    tileable = bool(step["tileable"])
    base_col = _hex_rgb(step["base_color"])
    acc_col = _hex_rgb(step["accent_color"])
    r_lo, r_hi = float(step["roughness_range"][0]), float(step["roughness_range"][1])
    metal_val = float(step["metallic"])

    if "lights" in step or "field" in step:
        if "lights" in step:
            import surface_capture
            def resize(a):
                return np.asarray(Image.fromarray(a).resize((size, size), Image.Resampling.LANCZOS))
            albedo_u8, measured_normal, height, details["capture"] = surface_capture.solve(step, dest, resolve, resize)
        else:
            import surface_fields
            path = resolve(step["input"]) if step.get("input") else None
            height, pixels = surface_fields.generate(step["field"], (size, size), step["seed"], path)
            details["field"] = surface_fields.derivatives(height)
            albedo_u8 = np.asarray(Image.fromarray(pixels).convert("RGB"))
        rough = r_hi - (r_hi - r_lo) * height
        metal = np.full_like(height, metal_val)
    elif step.get("input"):
        src_path = resolve(step["input"])
        with Image.open(src_path) as im:
            im_rgb = im.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
        tmp_dir = dest / "_tile_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        raw_path = tmp_dir / "raw.png"
        im_rgb.save(raw_path)
        if tileable:
            tiled_path = visual.tile({"input": str(raw_path)}, tmp_dir, Path, preserve_size=True)
            with Image.open(tiled_path) as tim:
                albedo_u8 = np.asarray(tim.convert("RGB"), dtype=np.uint8)
            height, _, _ = normalmap.load_height(tiled_path)
        else:
            albedo_u8 = np.asarray(im_rgb, dtype=np.uint8)
            height, _, _ = normalmap.load_height(raw_path)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        albedo_f = albedo_u8.astype(np.float64) / 255.0
        accent = 1.0 - height
        rough = np.clip(r_lo + (r_hi - r_lo) * (1.0 - height), 0.0, 1.0)
        metal = np.full((size, size), metal_val, dtype=np.float64)
    else:
        height, accent, var = _pattern_fields(step["pattern"], size, int(step["scale"]), rng)
        albedo_f = (
            base_col[None, None, :] * (1.0 - accent[:, :, None])
            + acc_col[None, None, :] * accent[:, :, None]
        )
        albedo_f = np.clip(albedo_f * (0.90 + 0.20 * var[:, :, None]), 0.0, 1.0)
        albedo_u8 = np.floor(albedo_f * 255.0 + 0.5).astype(np.uint8)
        details["periodic"] = True  # by construction, so blending the edges would only draw ghost joints there
        rough = np.clip(r_lo + (r_hi - r_lo) * (0.65 * accent + 0.35 * (1.0 - var)), 0.0, 1.0)
        metal = np.clip(metal_val * (1.0 - 0.7 * accent), 0.0, 1.0)

    ao = _cavity_ao(height, wrap_x=tileable, wrap_y=tileable)
    normals = normalmap.height_to_normals(
        height,
        strength=float(step["normal_strength"]),
        convention=step["normal_convention"],
        kernel="scharr",
        tileable=tileable,
    )
    normal_u8 = measured_normal if "lights" in step else normalmap.encode_normals(normals)
    regions, wrap = _tile_layout(step)
    return albedo_u8, normal_u8, height, rough, metal, ao, regions, wrap


def _tile_layout(step):
    size = step["size"]
    tileable = step["tileable"]
    regions = [{
        "id": "tile_full",
        "kind": "pbr_tile",
        "pixel_rect": [0, 0, size, size],
        "uv_rect": _uv_rect(0, 0, size, size, size, step["uv_origin"]),
        "wrap": {"u": "repeat" if tileable else "clamp", "v": "repeat" if tileable else "clamp"},
    }]
    wrap = {"u": "repeat" if tileable else "clamp", "v": "repeat" if tileable else "clamp"}
    return regions, wrap


def _generate_trim(step, dest, resolve, rng):
    """Horizontal architectural trim strips, U-periodic and V-clamped per strip."""
    size = int(step["size"])
    strips = int(step["strip_count"])
    pad = int(step["padding"])
    scale = int(step["scale"])
    base_col = _hex_rgb(step["base_color"])
    acc_col = _hex_rgb(step["accent_color"])
    r_lo, r_hi = float(step["roughness_range"][0]), float(step["roughness_range"][1])
    metal_val = float(step["metallic"])
    micro = _periodic_fbm(size, max(4, scale * 2), 4, rng)

    src_img = None
    if step.get("input"):
        with Image.open(resolve(step["input"])) as im:
            src_img = np.asarray(im.convert("RGB").resize((size, size), Image.Resampling.LANCZOS), dtype=np.float64) / 255.0

    height = np.full((size, size), 0.5, dtype=np.float64)
    albedo_f = np.broadcast_to(acc_col[None, None, :], (size, size, 3)).copy()
    rough = np.full((size, size), r_hi, dtype=np.float64)
    metal = np.full((size, size), metal_val * 0.3, dtype=np.float64)

    profiles = ("bevel_panel", "grooves", "rivet_band", "molding", "fluted", "step_trim")
    regions = []
    u_arr = np.linspace(0.0, 1.0, size, endpoint=False)[None, :]

    for i in range(strips):
        y0 = int(round(i * size / strips))
        y1 = int(round((i + 1) * size / strips))
        iy0 = y0 + pad
        iy1 = max(iy0 + 2, y1 - pad)
        sh = iy1 - iy0
        v_local = np.linspace(0.0, 1.0, sh)[:, None]
        edge_bevel = np.clip(np.minimum(v_local, 1.0 - v_local) / 0.14, 0.0, 1.0)
        prof = profiles[i % len(profiles)]

        if prof == "bevel_panel":
            panels = max(2, scale)
            ul = (u_arr * panels) % 1.0
            px_bev = np.clip(np.minimum(ul, 1.0 - ul) / 0.08, 0.0, 1.0)
            h_strip = 0.25 + 0.65 * np.minimum(edge_bevel, px_bev)
            m_strip = np.full((sh, size), metal_val)
        elif prof == "grooves":
            g = 0.5 + 0.5 * np.cos(v_local * 4.0 * 2.0 * math.pi)
            h_strip = 0.20 + 0.70 * edge_bevel * (0.45 + 0.55 * g)
            m_strip = np.full((sh, size), metal_val * 0.85)
        elif prof == "rivet_band":
            rivets = max(4, scale * 2)
            ul = ((u_arr * rivets) % 1.0) - 0.5
            vl = v_local - 0.5
            rdist = np.hypot(ul * 2.0, vl * 2.2)
            dome = np.clip(1.0 - rdist / 0.36, 0.0, 1.0)
            h_strip = np.clip(0.30 + 0.42 * edge_bevel + 0.28 * np.sqrt(dome), 0.0, 1.0)
            m_strip = np.clip(metal_val + 0.25 * dome, 0.0, 1.0)
        elif prof == "molding":
            curve = np.sin(v_local * math.pi) ** 0.65
            h_strip = 0.18 + 0.76 * curve
            m_strip = np.full((sh, size), metal_val * 0.6)
        elif prof == "fluted":
            flutes = max(6, scale * 4)
            fl = 0.5 + 0.5 * np.cos(u_arr * flutes * 2.0 * math.pi)
            h_strip = 0.22 + 0.68 * edge_bevel * (0.35 + 0.65 * fl)
            m_strip = np.full((sh, size), metal_val * 0.75)
        else:
            step_h = np.where((v_local > 0.22) & (v_local < 0.78), 0.88, 0.45)
            h_strip = 0.15 + 0.85 * edge_bevel * step_h
            m_strip = np.full((sh, size), metal_val)

        h_strip = np.clip(h_strip + 0.06 * (micro[iy0:iy1, :] - 0.5), 0.0, 1.0)
        height[iy0:iy1, :] = h_strip
        if src_img is not None:
            col = src_img[iy0:iy1, :] * (0.75 + 0.35 * h_strip[:, :, None])
        else:
            tint = 0.82 + 0.26 * ((i % 3) / 2.0)
            col = (
                base_col[None, None, :] * tint * h_strip[:, :, None]
                + acc_col[None, None, :] * (1.0 - h_strip[:, :, None])
            )
        albedo_f[iy0:iy1, :] = np.clip(col, 0.0, 1.0)
        rough[iy0:iy1, :] = np.clip(r_lo + (r_hi - r_lo) * (1.0 - 0.7 * h_strip), 0.0, 1.0)
        metal[iy0:iy1, :] = m_strip

        # Extrude top/bottom strip edges into vertical padding to prevent UV bleed across strips
        if pad > 0:
            height[y0:iy0, :] = height[iy0:iy0 + 1, :]
            height[iy1:y1, :] = height[iy1 - 1:iy1, :]
            albedo_f[y0:iy0, :] = albedo_f[iy0:iy0 + 1, :]
            albedo_f[iy1:y1, :] = albedo_f[iy1 - 1:iy1, :]
            rough[y0:iy0, :] = rough[iy0:iy0 + 1, :]
            rough[iy1:y1, :] = rough[iy1 - 1:iy1, :]
            metal[y0:iy0, :] = metal[iy0:iy0 + 1, :]
            metal[iy1:y1, :] = metal[iy1 - 1:iy1, :]

        regions.append({
            "id": f"strip_{i}",
            "kind": "trim_strip",
            "profile": prof,
            "pixel_rect": [0, iy0, size, sh],
            "uv_rect": _uv_rect(0, iy0, size, sh, size, step["uv_origin"]),
            "wrap": {"u": "repeat", "v": "clamp"},
        })

    albedo_u8 = np.floor(np.clip(albedo_f, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    ao = _cavity_ao(height, wrap_x=True, wrap_y=False)
    normals = normalmap.height_to_normals(
        height,
        strength=float(step["normal_strength"]),
        convention=step["normal_convention"],
        kernel="scharr",
        tileable=True,
    )
    normal_u8 = normalmap.encode_normals(normals)
    wrap = {"u": "repeat", "v": "clamp"}
    return albedo_u8, normal_u8, height, rough, metal, ao, regions, wrap


def _generate_decal(step, dest, resolve, rng):
    """Packed alpha-masked decal atlas with edge bleed and aligned PBR maps."""
    size = int(step["size"])
    count = int(step["decal_count"])
    pad = int(step["padding"])
    base_col = _hex_rgb(step["base_color"])
    acc_col = _hex_rgb(step["accent_color"])
    r_lo, r_hi = float(step["roughness_range"][0]), float(step["roughness_range"][1])
    metal_val = float(step["metallic"])
    micro = _periodic_fbm(size, 8, 4, rng)

    src_img = None
    if step.get("input"):
        with Image.open(resolve(step["input"])) as im:
            src_img = im.convert("RGBA")

    cols = math.ceil(math.sqrt(count))
    rows = math.ceil(count / cols)
    cell_w = size // cols
    cell_h = size // rows

    height = np.full((size, size), 0.5, dtype=np.float64)
    alpha = np.zeros((size, size), dtype=np.float64)
    rgb = np.zeros((size, size, 3), dtype=np.float64)
    rough = np.full((size, size), r_hi, dtype=np.float64)
    metal = np.zeros((size, size), dtype=np.float64)

    shapes = ("plate", "vent", "stain", "crack", "stripe_mark", "ring_badge")
    regions = []

    for idx in range(count):
        gr = idx // cols
        gc = idx % cols
        x0 = gc * cell_w + pad
        y0 = gr * cell_h + pad
        w = cell_w - 2 * pad
        h = cell_h - 2 * pad
        shape = shapes[idx % len(shapes)]

        lx = np.linspace(-1.0, 1.0, w)[None, :]
        ly = np.linspace(-1.0, 1.0, h)[:, None]
        rad = np.hypot(lx, ly)
        sub_m = micro[y0:y0 + h, x0:x0 + w]

        if src_img is not None and idx == 0:
            crop = np.asarray(src_img.resize((w, h), Image.Resampling.LANCZOS), dtype=np.float64) / 255.0
            a_cell = crop[:, :, 3] * (rad < 0.96)
            h_cell = 0.2126 * crop[:, :, 0] + 0.7152 * crop[:, :, 1] + 0.0722 * crop[:, :, 2]
            c_cell = crop[:, :, :3]
            m_cell = np.full((h, w), metal_val)
            r_cell = np.clip(r_lo + (r_hi - r_lo) * (1.0 - h_cell), 0.0, 1.0)
        elif shape == "plate":
            box = np.maximum(np.abs(lx), np.abs(ly))
            a_cell = np.clip((0.88 - box) / 0.06, 0.0, 1.0)
            bevel = np.clip((0.86 - box) / 0.14, 0.0, 1.0)
            bolts = np.zeros((h, w), dtype=np.float64)
            for bx in (-0.64, 0.64):
                for by in (-0.64, 0.64):
                    bolts = np.maximum(bolts, np.clip(1.0 - np.hypot(lx - bx, ly - by) / 0.12, 0.0, 1.0))
            h_cell = np.clip(0.5 + 0.32 * bevel + 0.18 * bolts + 0.05 * (sub_m - 0.5), 0.0, 1.0)
            c_cell = base_col[None, None, :] * (0.85 + 0.25 * bevel[:, :, None]) + acc_col[None, None, :] * 0.15 * bolts[:, :, None]
            m_cell = np.full((h, w), max(metal_val, 0.5)) * a_cell
            r_cell = np.clip(r_lo + (r_hi - r_lo) * (1.0 - 0.5 * bevel), 0.0, 1.0)
        elif shape == "vent":
            box = np.maximum(np.abs(lx), np.abs(ly))
            a_cell = np.clip((0.86 - box) / 0.05, 0.0, 1.0)
            slats = 0.5 + 0.5 * np.sin((ly * 5.0) * math.pi)
            inner = (np.abs(lx) < 0.72) & (np.abs(ly) < 0.72)
            h_cell = np.where(inner, 0.25 + 0.55 * slats, 0.78)
            c_cell = np.where(inner[:, :, None], acc_col[None, None, :] * (0.5 + 0.6 * slats[:, :, None]), base_col[None, None, :])
            m_cell = np.full((h, w), max(metal_val, 0.4)) * a_cell
            r_cell = np.clip(r_lo + (r_hi - r_lo) * (1.0 - 0.6 * h_cell), 0.0, 1.0)
        elif shape == "stain":
            blob = 1.0 - rad - 0.35 * (sub_m - 0.5)
            a_cell = np.clip(blob * 2.2, 0.0, 0.92)
            h_cell = np.clip(0.5 - 0.12 * a_cell + 0.08 * (sub_m - 0.5), 0.0, 1.0)
            c_cell = acc_col[None, None, :] * (0.7 + 0.4 * sub_m[:, :, None])
            m_cell = np.zeros((h, w), dtype=np.float64)
            r_cell = np.clip(r_lo * 0.5 + (r_hi - r_lo) * (1.0 - a_cell), 0.05, 1.0)
        elif shape == "crack":
            # Branched radial fracture mask
            ang = np.arctan2(ly, lx)
            spokes = np.abs(np.sin(ang * 2.5 + sub_m * 3.0))
            branch = np.clip(1.0 - spokes / 0.14, 0.0, 1.0) * np.clip((0.92 - rad) * 3.0, 0.0, 1.0)
            a_cell = np.clip(branch * 1.4, 0.0, 1.0)
            h_cell = np.clip(0.5 - 0.42 * a_cell, 0.0, 1.0)
            c_cell = acc_col[None, None, :] * 0.55
            m_cell = np.zeros((h, w), dtype=np.float64)
            r_cell = np.full((h, w), min(1.0, r_hi + 0.1))
        elif shape == "stripe_mark":
            box = np.maximum(np.abs(lx), np.abs(ly) * 1.6)
            a_cell = np.clip((0.86 - box) / 0.06, 0.0, 1.0)
            diag = (((lx + ly) * 3.5) % 1.0) < 0.5
            h_cell = np.clip(0.5 + 0.14 * a_cell + 0.06 * (sub_m - 0.5), 0.0, 1.0)
            c_cell = np.where(diag[:, :, None], base_col[None, None, :] * 1.15, acc_col[None, None, :] * 0.7)
            m_cell = np.full((h, w), metal_val * 0.3) * a_cell
            r_cell = np.clip(r_lo + (r_hi - r_lo) * 0.6, 0.0, 1.0)
        else:  # ring_badge
            ring = np.clip(1.0 - np.abs(rad - 0.62) / 0.18, 0.0, 1.0)
            core = np.clip(1.0 - rad / 0.28, 0.0, 1.0)
            a_cell = np.clip(np.maximum(ring, core) * 1.5, 0.0, 1.0)
            h_cell = np.clip(0.5 + 0.35 * np.maximum(ring, core), 0.0, 1.0)
            c_cell = base_col[None, None, :] * ring[:, :, None] + acc_col[None, None, :] * core[:, :, None]
            m_cell = np.full((h, w), max(metal_val, 0.6)) * a_cell
            r_cell = np.clip(r_lo + (r_hi - r_lo) * 0.4, 0.0, 1.0)

        alpha[y0:y0 + h, x0:x0 + w] = np.clip(a_cell, 0.0, 1.0)
        height[y0:y0 + h, x0:x0 + w] = 0.5 * (1.0 - a_cell) + h_cell * a_cell
        rgb[y0:y0 + h, x0:x0 + w] = np.clip(c_cell, 0.0, 1.0)
        rough[y0:y0 + h, x0:x0 + w] = r_hi * (1.0 - a_cell) + r_cell * a_cell
        metal[y0:y0 + h, x0:x0 + w] = m_cell

        regions.append({
            "id": f"decal_{idx}",
            "kind": "decal",
            "shape": shape,
            "pixel_rect": [int(x0), int(y0), int(w), int(h)],
            "uv_rect": _uv_rect(x0, y0, w, h, size, step["uv_origin"]),
            "wrap": {"u": "clamp", "v": "clamp"},
            "padding_px": pad,
        })

    rgb = _dilate_rgb_by_alpha(rgb, alpha, passes=max(4, min(12, pad)))
    rgba_u8 = np.concatenate((
        np.floor(np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8),
        np.floor(np.clip(alpha, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)[:, :, None],
    ), axis=-1)
    ao = _cavity_ao(height, wrap_x=False, wrap_y=False)
    normals = normalmap.height_to_normals(
        height,
        strength=float(step["normal_strength"]),
        convention=step["normal_convention"],
        kernel="scharr",
        tileable=False,
    )
    normal_u8 = normalmap.encode_normals(normals)
    wrap = {"u": "clamp", "v": "clamp"}
    return rgba_u8, normal_u8, height, rough, metal, ao, regions, wrap


def _build_preview(mode, albedo_u8, normal_u8, orm_u8, regions):
    """Compose a review sheet: repeat-check or UV guide + normal and ORM panels."""
    thumb = 256
    if mode == "pbr":
        a_im = Image.fromarray(albedo_u8, mode="RGB").resize((thumb // 2, thumb // 2), Image.Resampling.LANCZOS)
        rep = Image.fromarray(np.tile(np.asarray(a_im), (2, 2, 1)), mode="RGB")
        n_im = Image.fromarray(normal_u8, mode="RGB").resize((thumb, thumb), Image.Resampling.LANCZOS)
        o_im = Image.fromarray(orm_u8, mode="RGB").resize((thumb, thumb), Image.Resampling.LANCZOS)
        out = Image.new("RGB", (thumb * 3, thumb))
        out.paste(rep, (0, 0))
        out.paste(n_im, (thumb, 0))
        out.paste(o_im, (thumb * 2, 0))
        return out

    if mode == "trim":
        a_im = Image.fromarray(albedo_u8, mode="RGB").resize((thumb, thumb), Image.Resampling.LANCZOS)
        rep = Image.new("RGB", (thumb * 2, thumb))
        rep.paste(a_im, (0, 0))
        rep.paste(a_im, (thumb, 0))
        draw = ImageDraw.Draw(rep)
        scale = thumb / albedo_u8.shape[0]
        for reg in regions:
            x, y, w, h = reg["pixel_rect"]
            draw.line([(0, int(y * scale)), (thumb * 2 - 1, int(y * scale))], fill=(245, 200, 70), width=1)
        n_im = Image.fromarray(normal_u8, mode="RGB").resize((thumb, thumb), Image.Resampling.LANCZOS)
        out = Image.new("RGB", (thumb * 3, thumb))
        out.paste(rep, (0, 0))
        out.paste(n_im, (thumb * 2, 0))
        return out

    # decal: composite RGBA over neutral checkerboard + draw UV rect outlines
    h, w = albedo_u8.shape[:2]
    ys, xs = np.indices((h, w))
    chk = (((xs // 16) + (ys // 16)) % 2 == 0)
    bg = np.where(chk[:, :, None], 165, 125).astype(np.float64)
    a = albedo_u8[:, :, 3:4].astype(np.float64) / 255.0
    comp = np.floor(albedo_u8[:, :, :3].astype(np.float64) * a + bg * (1.0 - a) + 0.5).astype(np.uint8)
    c_im = Image.fromarray(comp, mode="RGB")
    draw = ImageDraw.Draw(c_im)
    for reg in regions:
        rx, ry, rw, rh = reg["pixel_rect"]
        draw.rectangle([rx, ry, rx + rw - 1, ry + rh - 1], outline=(70, 220, 130), width=2)
    c_im = c_im.resize((thumb, thumb), Image.Resampling.LANCZOS)
    n_im = Image.fromarray(normal_u8, mode="RGB").resize((thumb, thumb), Image.Resampling.LANCZOS)
    o_im = Image.fromarray(orm_u8, mode="RGB").resize((thumb, thumb), Image.Resampling.LANCZOS)
    out = Image.new("RGB", (thumb * 3, thumb))
    out.paste(c_im, (0, 0))
    out.paste(n_im, (thumb, 0))
    out.paste(o_im, (thumb * 2, 0))
    return out


def _generate_maps(step, dest, resolve, details):
    if "parts" in step:
        details["pattern"] = "parts"
        return parts.sheet(step, resolve, _uv_rect)
    if "layers" in step:
        from .blend import blend
        details["pattern"] = "layers"
        maps, details["layers"] = blend(step, dest, resolve)
        return maps, *_tile_layout(step)

    rng = np.random.default_rng(int(step["seed"]))
    mode = step["mode"]
    if mode == "pbr":
        generated = _generate_pbr(step, dest, resolve, rng, details)
    elif mode == "trim":
        generated = _generate_trim(step, dest, resolve, rng)
    else:
        generated = _generate_decal(step, dest, resolve, rng)
    albedo, normal, height, rough, metal, ao, regions, wrap = generated

    def encode(data):
        return np.floor(np.clip(data, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

    orm = np.stack([encode(data) for data in (ao, rough, metal)], axis=-1)
    return dict(albedo=albedo, normal=normal, height=encode(height), orm=orm), regions, wrap


def run(step, dest, resolve, render):
    del render
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    if "kit" in step:
        from .plan import kit_options
        step = {**step, **kit_options(resolve(step["kit"]))}
    mode, size = step["mode"], step["size"]
    details = {}
    maps, regions, wrap = _generate_maps(step, dest, resolve, details)
    for i, name in enumerate(("ao", "roughness", "metallic")):
        maps[name] = maps["orm"][..., i]
    if "palette" in step:
        maps["albedo"] = parts.apply_palette(maps["albedo"], step["palette"])
        details["palette"] = step["palette"]
    if "parts" in step:
        parts.save_parts(dest, regions, maps)
    for region in regions:
        region["physical_size_m"] = [v / step["texels_per_meter"] for v in region["pixel_rect"][2:]]
    seam = _seam_delta(maps["albedo"], wrap["u"] == "repeat", wrap["v"] == "repeat", details.pop("periodic", False))
    for name, pixels in maps.items():
        Image.fromarray(pixels).save(dest / (name + ".png"))
    _build_preview(mode, maps["albedo"], maps["normal"], maps["orm"], regions).save(dest / "preview.png")

    conventions = {
        "uv_origin": step["uv_origin"],
        "uv_axes": "+U right, +V up" if step["uv_origin"] == "bottom-left" else "+U right, +V down",
        "wrap_mode": wrap,
        "texels_per_meter": float(step["texels_per_meter"]),
        "physical_size_m": [round(size / float(step["texels_per_meter"]), 4)] * 2,
        "normal_space": "tangent",
        "normal_convention": step["normal_convention"],
        "normal_y_axis": "+Y up" if step["normal_convention"] == "opengl" else "+Y down",
        "alpha": "straight" if mode == "decal" else "opaque",
        "orm_packing": {"r": "ao", "g": "roughness", "b": "metallic"},
        "color_spaces": {
            "albedo": "sRGB",
            "normal": "linear",
            "height": "linear",
            "roughness": "linear",
            "metallic": "linear",
            "ao": "linear",
            "orm": "linear",
        },
    }

    uv_doc = {
        "schema": "artpipe.uv_layout.v1",
        "mode": mode,
        "size": [size, size],
        "uv_origin": step["uv_origin"],
        "wrap_mode": wrap,
        "texels_per_meter": float(step["texels_per_meter"]),
        "region_count": len(regions),
        "regions": regions,
    }
    (dest / "uv_layout.json").write_text(json.dumps(uv_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    report = {
        "schema": "artpipe.materialset.v1",
        "mode": mode,
        "pattern": step["pattern"],
        "input_used": bool(step.get("input") or step.get("sources")),
        "size": [size, size],
        "tileable": bool(step["tileable"]) if mode == "pbr" else (mode == "trim"),
        "conventions": conventions,
        "metrics": {
            "seam_delta": seam,
            "region_count": len(regions),
            **{name + "_mean": round(float(maps[name].mean()) / 255, 4)
               for name in ("roughness", "metallic", "ao")},
        },
        "files": {
            "albedo": "albedo.png",
            "normal": "normal.png",
            "height": "height.png",
            "roughness": "roughness.png",
            "metallic": "metallic.png",
            "ao": "ao.png",
            "orm": "orm.png",
            "uv_layout": "uv_layout.json",
            "preview": "preview.png",
        },
    }
    report.update(details)
    if "lights" in step:
        import surface_capture
        report["files"].update({f[:-4]: f for f in surface_capture.outputs(step)})
        report["pattern"] = "measured"
    elif "field" in step:
        report["pattern"] = "field"
    if "pack" in step:
        import surface_fields
        names = {c.lstrip("!").split(".")[0] for c in step["pack"] if isinstance(c, str)}
        images = {}
        for name in names or {"albedo"}:
            with Image.open(dest / (name + ".png")) as source:
                images[name] = source.copy()
        surface_fields.packed(step["pack"], images).save(dest / "packed.png")
        report["files"]["packed"] = "packed.png"
        conventions["packed"] = step["pack"]
        conventions["color_spaces"]["packed"] = step["pack_space"]
    primary = dest / "materialset.json"
    primary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return primary


def measure(step, path):
    dest = Path(path).parent
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    uv_doc = json.loads((dest / "uv_layout.json").read_text(encoding="utf-8"))
    expected_size = tuple(report["size"])

    maps_ok = True
    for name in ("albedo.png", "normal.png", "height.png", "roughness.png", "metallic.png", "ao.png", "orm.png"):
        p = dest / name
        if not p.is_file():
            maps_ok = False
            break
        with Image.open(p) as im:
            if im.size != expected_size:
                maps_ok = False
                break
            if name == "albedo.png" and report["mode"] == "decal" and "A" not in im.getbands():
                maps_ok = False
                break

    uv_ok = bool(uv_doc.get("regions"))
    rects = []
    for reg in uv_doc.get("regions", []):
        u0, v0, u1, v1 = reg["uv_rect"]
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (u0, v0, u1, v1)):
            uv_ok = False
            break
        if not (0.0 <= u0 < u1 <= 1.0 and 0.0 <= v0 < v1 <= 1.0):
            uv_ok = False
            break
        for pu0, pv0, pu1, pv1 in rects:
            if not (u1 <= pu0 + 1e-6 or pu1 <= u0 + 1e-6 or v1 <= pv0 + 1e-6 or pv1 <= v0 + 1e-6):
                uv_ok = False
                break
        rects.append((u0, v0, u1, v1))

    return {
        "maps_aligned": maps_ok,
        "uv_valid": uv_ok,
        "seam_delta": float(report["metrics"]["seam_delta"]),
    }

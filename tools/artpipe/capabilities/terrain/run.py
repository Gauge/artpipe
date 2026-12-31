"""Procedural and input-driven terrain erosion, masks, glTF mesh."""

import json
import math
from pathlib import Path
import struct

import numpy as np
from PIL import Image

import normalmap


def _smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _value_noise_2d(size, freq, rng, tileable):
    """Deterministic 2D smooth value noise on a size x size grid."""
    if tileable:
        period = max(2, int(round(freq)))
        grid = rng.random((period, period), dtype=np.float64)
        coords = np.linspace(0.0, period, size, endpoint=False)
        x0 = np.floor(coords).astype(np.int64) % period
        x1 = (x0 + 1) % period
        fx = coords - np.floor(coords)
    else:
        period = max(2, int(math.ceil(freq)) + 2)
        grid = rng.random((period, period), dtype=np.float64)
        coords = np.linspace(0.0, freq, size, endpoint=True)
        x0 = np.floor(coords).astype(np.int64)
        x1 = np.minimum(x0 + 1, period - 1)
        fx = coords - np.floor(coords)

    u = fx * fx * (3.0 - 2.0 * fx)
    v = u[:, None]
    u = u[None, :]

    c00 = grid[np.ix_(x0, x0)]
    c10 = grid[np.ix_(x0, x1)]
    c01 = grid[np.ix_(x1, x0)]
    c11 = grid[np.ix_(x1, x1)]
    top = c00 + (c10 - c00) * u
    bot = c01 + (c11 - c01) * u
    return top + (bot - top) * v


def _synthesize_height(step, rng):
    size = step["size"]
    octaves = step["octaves"]
    freq = float(step["frequency"])
    persistence = float(step["persistence"])
    lacunarity = float(step["lacunarity"])
    ridge = float(step["ridge"])
    falloff = float(step["falloff"])
    tileable = bool(step["tileable"])

    height = np.zeros((size, size), dtype=np.float64)
    amp = 1.0
    amp_sum = 0.0
    cur_freq = freq

    for _ in range(octaves):
        n = _value_noise_2d(size, cur_freq, rng, tileable)
        if ridge > 0.0:
            ridged = 1.0 - np.abs(2.0 * n - 1.0)
            ridged = ridged * ridged
            n = (1.0 - ridge) * n + ridge * ridged
        height += n * amp
        amp_sum += amp
        amp *= persistence
        cur_freq *= lacunarity

    height /= max(amp_sum, 1e-8)
    lo, hi = float(height.min()), float(height.max())
    if hi - lo > 1e-8:
        height = (height - lo) / (hi - lo)

    if falloff > 0.0:
        lin = np.linspace(-1.0, 1.0, size, dtype=np.float64)
        gx, gy = np.meshgrid(lin, lin)
        dist = np.hypot(gx, gy)
        mask = 1.0 - _smoothstep(0.45, 1.05, dist)
        height = height * ((1.0 - falloff) + falloff * mask)

    return np.clip(height, 0.0, 1.0)


def _hydraulic_erosion(height, iterations, strength, rng, tileable):
    """Batched vectorized particle-based hydraulic erosion."""
    if iterations <= 0 or strength <= 0.0:
        return height.copy(), np.zeros_like(height)

    h = height.astype(np.float64, copy=True)
    size = h.shape[0]
    batch = min(512, max(1, iterations))
    max_steps = 36
    inertia = 0.25
    gravity = 4.0
    evap = 0.03
    capacity_factor = 4.0 * strength
    erode_rate = 0.35 * strength
    deposit_rate = 0.35 * strength
    min_slope = 0.01

    remaining = iterations
    while remaining > 0:
        n = min(batch, remaining)
        remaining -= n
        if tileable:
            px = rng.uniform(0.0, size - 1e-6, size=n)
            py = rng.uniform(0.0, size - 1e-6, size=n)
        else:
            px = rng.uniform(1.0, size - 2.001, size=n)
            py = rng.uniform(1.0, size - 2.001, size=n)
        dx = np.zeros(n, dtype=np.float64)
        dy = np.zeros(n, dtype=np.float64)
        speed = np.ones(n, dtype=np.float64)
        water = np.ones(n, dtype=np.float64)
        sediment = np.zeros(n, dtype=np.float64)
        alive = np.ones(n, dtype=bool)

        for _ in range(max_steps):
            if not np.any(alive):
                break
            idx = np.nonzero(alive)[0]
            x = px[idx]
            y = py[idx]
            ix = np.floor(x).astype(np.int64)
            iy = np.floor(y).astype(np.int64)
            fx = x - ix
            fy = y - iy

            if tileable:
                ix0 = ix % size
                iy0 = iy % size
                ix1 = (ix0 + 1) % size
                iy1 = (iy0 + 1) % size
            else:
                ix0 = np.clip(ix, 0, size - 2)
                iy0 = np.clip(iy, 0, size - 2)
                ix1 = ix0 + 1
                iy1 = iy0 + 1

            h00 = h[iy0, ix0]
            h10 = h[iy0, ix1]
            h01 = h[iy1, ix0]
            h11 = h[iy1, ix1]

            gx = (h10 - h00) * (1.0 - fy) + (h11 - h01) * fy
            gy = (h01 - h00) * (1.0 - fx) + (h11 - h10) * fx
            old_h = (h00 * (1.0 - fx) + h10 * fx) * (1.0 - fy) + (h01 * (1.0 - fx) + h11 * fx) * fy

            ndx = dx[idx] * inertia - gx * (1.0 - inertia)
            ndy = dy[idx] * inertia - gy * (1.0 - inertia)
            norm = np.hypot(ndx, ndy)
            zero = norm < 1e-8
            if np.any(zero):
                ang = rng.uniform(0.0, 2.0 * math.pi, size=int(np.sum(zero)))
                ndx[zero] = np.cos(ang)
                ndy[zero] = np.sin(ang)
                norm[zero] = 1.0
            ndx /= norm
            ndy /= norm

            nx = x + ndx
            ny = y + ndy
            if tileable:
                nx = np.mod(nx, size)
                ny = np.mod(ny, size)
                in_bounds = np.ones(len(idx), dtype=bool)
            else:
                in_bounds = (nx >= 1.0) & (nx < size - 2.0) & (ny >= 1.0) & (ny < size - 2.0)

            nix = np.floor(np.where(in_bounds, nx, x)).astype(np.int64)
            niy = np.floor(np.where(in_bounds, ny, y)).astype(np.int64)
            nfx = np.where(in_bounds, nx, x) - nix
            nfy = np.where(in_bounds, ny, y) - niy
            if tileable:
                nix0 = nix % size
                niy0 = niy % size
                nix1 = (nix0 + 1) % size
                niy1 = (niy0 + 1) % size
            else:
                nix0 = np.clip(nix, 0, size - 2)
                niy0 = np.clip(niy, 0, size - 2)
                nix1 = nix0 + 1
                niy1 = niy0 + 1

            new_h = (
                (h[niy0, nix0] * (1.0 - nfx) + h[niy0, nix1] * nfx) * (1.0 - nfy)
                + (h[niy1, nix0] * (1.0 - nfx) + h[niy1, nix1] * nfx) * nfy
            )
            delta_h = new_h - old_h

            cap = np.maximum(-delta_h, min_slope) * speed[idx] * water[idx] * capacity_factor
            sed = sediment[idx]
            deposit_mask = (sed > cap) | (delta_h > 0.0)
            amount_dep = np.where(
                delta_h > 0.0,
                np.minimum(delta_h, sed),
                (sed - cap) * deposit_rate,
            )
            amount_ero = np.minimum((cap - sed) * erode_rate, np.maximum(-delta_h, 0.0))
            delta_surface = np.where(deposit_mask, amount_dep, -amount_ero)
            delta_surface = np.where(in_bounds, delta_surface, 0.0)

            w00 = (1.0 - fx) * (1.0 - fy)
            w10 = fx * (1.0 - fy)
            w01 = (1.0 - fx) * fy
            w11 = fx * fy
            np.add.at(h, (iy0, ix0), delta_surface * w00)
            np.add.at(h, (iy0, ix1), delta_surface * w10)
            np.add.at(h, (iy1, ix0), delta_surface * w01)
            np.add.at(h, (iy1, ix1), delta_surface * w11)

            sediment[idx] = np.maximum(0.0, sed - delta_surface)
            speed[idx] = np.sqrt(np.maximum(0.05, speed[idx] ** 2 - delta_h * gravity))
            water[idx] *= 1.0 - evap
            dx[idx] = ndx
            dy[idx] = ndy
            px[idx] = nx
            py[idx] = ny
            alive[idx] = in_bounds & (water[idx] > 0.02)

    h = np.clip(h, 0.0, 1.0)
    return h, h - height


def _thermal_erosion(height, iterations, talus_angle, world_size, height_scale, tileable):
    """Vectorized 8-neighbor talus-angle thermal relaxation."""
    if iterations <= 0:
        return height
    h = height.astype(np.float64, copy=True)
    size = h.shape[0]
    cell_size = world_size / (size if tileable else size - 1)
    talus_norm = math.tan(math.radians(talus_angle)) * cell_size / max(height_scale, 1e-6)
    offsets = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
               (-1, -1, math.sqrt(2.0)), (-1, 1, math.sqrt(2.0)),
               (1, -1, math.sqrt(2.0)), (1, 1, math.sqrt(2.0))]
    pad_mode = "wrap" if tileable else "edge"

    for _ in range(iterations):
        padded = np.pad(h, 1, mode=pad_mode)
        delta = np.zeros_like(h)
        for dy, dx, dist in offsets:
            nbr = padded[1 + dy:1 + dy + size, 1 + dx:1 + dx + size]
            diff = h - nbr
            excess = diff - talus_norm * dist
            move = np.where(excess > 0.0, excess * 0.12, 0.0)
            delta -= move
            # Conservation: distribute to neighbor via reverse shift
            rev_excess = (nbr - h) - talus_norm * dist
            recv = np.where(rev_excess > 0.0, rev_excess * 0.12, 0.0)
            delta += recv
        h = np.clip(h + delta * 0.5, 0.0, 1.0)
    return h


def _d8_flow_accumulation(height, tileable):
    """Steepest-descent D8 flow accumulation."""
    size = height.shape[0]
    pad_mode = "wrap" if tileable else "edge"
    padded = np.pad(height, 1, mode=pad_mode)
    offsets = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
               (-1, -1, math.sqrt(2.0)), (-1, 1, math.sqrt(2.0)),
               (1, -1, math.sqrt(2.0)), (1, 1, math.sqrt(2.0))]

    best_slope = np.zeros((size, size), dtype=np.float64)
    target_r = np.arange(size, dtype=np.int64)[:, None] * np.ones((1, size), dtype=np.int64)
    target_c = np.ones((size, 1), dtype=np.int64) * np.arange(size, dtype=np.int64)[None, :]
    has_out = np.zeros((size, size), dtype=bool)

    rows = np.arange(size, dtype=np.int64)[:, None]
    cols = np.arange(size, dtype=np.int64)[None, :]
    for dy, dx, dist in offsets:
        nbr = padded[1 + dy:1 + dy + size, 1 + dx:1 + dx + size]
        slope = (height - nbr) / dist
        better = slope > best_slope
        if not tileable:
            nr = rows + dy
            nc = cols + dx
            valid = (nr >= 0) & (nr < size) & (nc >= 0) & (nc < size)
            better &= valid
            nr = np.clip(nr, 0, size - 1)
            nc = np.clip(nc, 0, size - 1)
        else:
            nr = (rows + dy) % size
            nc = (cols + dx) % size
        best_slope = np.where(better, slope, best_slope)
        target_r = np.where(better, nr, target_r)
        target_c = np.where(better, nc, target_c)
        has_out |= better

    flat_target = (target_r * size + target_c).ravel()
    flat_has_out = has_out.ravel()
    order = np.argsort(-height.ravel())
    acc = np.ones(size * size, dtype=np.float64)
    for idx in order:
        if flat_has_out[idx]:
            acc[flat_target[idx]] += acc[idx]
    acc = acc.reshape(size, size)
    log_acc = np.log1p(acc - 1.0)
    hi = float(log_acc.max())
    norm_flow = log_acc / hi if hi > 1e-8 else np.zeros_like(log_acc)
    return acc, norm_flow


def _slope_and_normals(height, world_size, height_scale, tileable):
    """Compute world-space slope in degrees and unit Y-up world normals."""
    size = height.shape[0]
    cell = world_size / (size if tileable else size - 1)
    y_m = height * height_scale
    pad = np.pad(y_m, 1, mode="wrap" if tileable else "edge")
    dh_dx = (pad[1:-1, 2:] - pad[1:-1, :-2]) / (2.0 * cell)
    dh_dz = (pad[2:, 1:-1] - pad[:-2, 1:-1]) / (2.0 * cell)
    grad = np.hypot(dh_dx, dh_dz)
    slope_deg = np.degrees(np.arctan(grad))
    nx = -dh_dx
    ny = np.ones_like(dh_dx)
    nz = -dh_dz
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    world_normals = np.stack((nx * inv_len, ny * inv_len, nz * inv_len), axis=-1)
    return slope_deg, world_normals


def _snow_level(step):
    """The given level, else 0.78 on ground tall enough for a cap, rising out of reach on low or gentle ground."""
    if "snow_level" in step:
        return float(step["snow_level"])
    height = float(step["height_scale"])
    tall = min(height / 20, height / float(step["world_size"]) / .15)
    return .78 + .3 * float(np.clip(2 - 2*tall, 0, 1))


def _biome_masks(height, slope_deg, norm_flow, sediment, water_level, snow_level, cliff_angle):
    """Compute RGB biome splat weights and RGB flow/water/sediment mask."""
    cliff = _smoothstep(max(1.0, cliff_angle - 8.0), min(89.0, cliff_angle + 8.0), slope_deg)
    # Above 1 the level itself is out of reach, so keep the upper edge there.
    snow_raw = _smoothstep(max(0.0, snow_level - 0.08), max(snow_level, min(1.0, snow_level + 0.08)), height)
    highland = snow_raw * (1.0 - cliff * 0.7)
    lowland = np.clip(1.0 - cliff - highland, 0.0, 1.0)
    total = np.maximum(lowland + cliff + highland, 1e-8)
    biome_rgb = np.stack((lowland / total, cliff / total, highland / total), axis=-1)

    water = 1.0 - _smoothstep(max(0.0, water_level - 0.03), min(1.0, water_level + 0.04), height)
    sed_abs = np.abs(sediment)
    sed_hi = float(np.percentile(sed_abs, 99.0)) if sed_abs.size else 0.0
    sed_norm = np.clip(sed_abs / max(sed_hi, 1e-6), 0.0, 1.0)
    flow_rgb = np.stack((norm_flow, water, sed_norm), axis=-1)
    return biome_rgb, flow_rgb, water


def _write_layers(dest, layers, height, slope, flow):
    """Consume remaining coverage from the top down so stored bytes sum to 255."""
    (dest / "masks").mkdir()
    fields = {"height": height, "slope": slope, "flow": flow}
    remaining = np.full(height.shape, 255, dtype=np.uint8)
    records = []
    for row in reversed(layers):
        weight = np.ones_like(height)
        for key, values in fields.items():
            if key in row:
                lo, hi, feather = row[key]
                distance = np.maximum(lo - values, values - hi)
                weight *= (1 - _smoothstep(0, feather, distance) if feather
                           else distance <= 0)
        pixels = np.rint(weight * remaining).astype(np.uint8)
        remaining -= pixels
        leaf = f"masks/{row['id']}.png"
        Image.fromarray(pixels).save(dest / leaf)
        records.append({**row, "mask": leaf, "fraction": float(pixels.mean() / 255)})
    return records[::-1]


def _render_preview(height, world_normals, biome_rgb, flow_rgb):
    """Shaded relief color map with biome tints, water and rivers."""
    sun = np.array([-0.55, 0.72, -0.42], dtype=np.float64)
    sun /= np.linalg.norm(sun)
    ndotl = np.clip(np.sum(world_normals * sun[None, None, :], axis=-1), 0.0, 1.0)
    shade = 0.30 + 0.70 * ndotl

    c_low = np.array([0.34, 0.49, 0.27])
    c_cliff = np.array([0.46, 0.43, 0.39])
    c_high = np.array([0.86, 0.89, 0.92])
    c_water = np.array([0.16, 0.36, 0.56])
    c_river = np.array([0.22, 0.48, 0.70])

    albedo = (
        biome_rgb[:, :, 0:1] * c_low
        + biome_rgb[:, :, 1:2] * c_cliff
        + biome_rgb[:, :, 2:3] * c_high
    )
    river_mix = np.clip((flow_rgb[:, :, 0] - 0.55) * 1.8, 0.0, 0.75)[:, :, None]
    albedo = albedo * (1.0 - river_mix) + c_river * river_mix
    water_mix = flow_rgb[:, :, 1:2]
    albedo = albedo * (1.0 - water_mix) + c_water * water_mix

    lit = np.clip(albedo * shade[:, :, None], 0.0, 1.0)
    mesh_albedo_u8 = np.floor(np.clip(albedo, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    preview_u8 = np.floor(lit * 255.0 + 0.5).astype(np.uint8)

    return mesh_albedo_u8, preview_u8


def _write_terrain_glb(dest, height, world_normals, step, albedo_bytes, normal_bytes, orm_bytes=None):
    """Write a self-contained right-handed Y-up glTF 2.0 terrain mesh."""
    size = height.shape[0]
    stride = int(step["mesh_step"])
    world_size = float(step["world_size"])
    height_scale = float(step["height_scale"])
    skirt_depth = float(step["skirt_depth"])

    cells = size if step["tileable"] else size - 1
    x, z, columns, rows = step.get("chunk", [0, 0, 1, 1])

    def axis(index, parts):
        count = cells // parts
        local = np.append(np.arange(0, count, stride), count)
        global_ids = index * count + local
        # Periodic maps have no stored duplicate row. Sample the first pixel
        # centre again at the far edge and leave the UVs continuous.
        uv = (global_ids + .5) / size if step["tileable"] else global_ids / cells
        return global_ids % size, (local / count - .5) * (world_size / parts), uv

    ix, px, u = axis(x, columns)
    iz, pz, v = axis(z, rows)
    nx, nz = len(ix), len(iz)
    sub_h = height[np.ix_(iz, ix)]
    sub_n = world_normals[np.ix_(iz, ix)]
    u_grid, v_grid = np.meshgrid(u, v)
    xs, zs = np.meshgrid(px, pz)
    ys = sub_h.astype(np.float32) * height_scale

    positions = np.stack((xs, ys, zs), axis=-1).reshape(-1, 3).astype(np.float32)
    normals = sub_n.reshape(-1, 3).astype(np.float32)
    uvs = np.stack((u_grid, v_grid), axis=-1).reshape(-1, 2).astype(np.float32)

    r_idx, c_idx = np.meshgrid(np.arange(nz - 1, dtype=np.uint32),
                               np.arange(nx - 1, dtype=np.uint32), indexing="ij")
    i00 = (r_idx * nx + c_idx).ravel()
    i10 = i00 + 1
    i01 = i00 + nx
    i11 = i01 + 1
    # Counter-clockwise winding viewed from +Y: (i00, i01, i10) and (i10, i01, i11)
    tris = np.stack((i00, i01, i10, i10, i01, i11), axis=-1).ravel()

    if skirt_depth > 0.0:
        skirt_pos = []
        skirt_nrm = []
        skirt_uv = []
        skirt_tris = []
        base_v = positions.shape[0]
        # Four perimeter chains oriented so skirt faces outward
        edges = [
            ([(0, c) for c in range(nx)], [0.0, 0.0, -1.0]),
            ([(r, nx - 1) for r in range(nz)], [1.0, 0.0, 0.0]),
            ([(nz - 1, c) for c in range(nx - 1, -1, -1)], [0.0, 0.0, 1.0]),
            ([(r, 0) for r in range(nz - 1, -1, -1)], [-1.0, 0.0, 0.0]),
        ]
        for chain, face_n in edges:
            start = base_v + len(skirt_pos)
            for r, c in chain:
                vi = r * nx + c
                top_p = positions[vi]
                bot_p = np.array([top_p[0], -skirt_depth, top_p[2]], dtype=np.float32)
                skirt_pos.extend([top_p, bot_p])
                skirt_nrm.extend([face_n, face_n])
                skirt_uv.extend([uvs[vi], uvs[vi]])
            for k in range(len(chain) - 1):
                t0 = start + 2 * k
                b0 = t0 + 1
                t1 = t0 + 2
                b1 = t0 + 3
                skirt_tris.extend([t0, t1, b0, t1, b1, b0])
        positions = np.vstack((positions, np.asarray(skirt_pos, dtype=np.float32)))
        normals = np.vstack((normals, np.asarray(skirt_nrm, dtype=np.float32)))
        uvs = np.vstack((uvs, np.asarray(skirt_uv, dtype=np.float32)))
        tris = np.concatenate((tris, np.asarray(skirt_tris, dtype=np.uint32)))

    use_u32 = positions.shape[0] > 65535
    index_arr = tris.astype(np.uint32 if use_u32 else np.uint16)
    index_comp_type = 5125 if use_u32 else 5123

    binary = bytearray()
    views = []

    def add_view(raw, target=None):
        while len(binary) % 4:
            binary.append(0)
        offset = len(binary)
        binary.extend(raw)
        entry = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw)}
        if target is not None:
            entry["target"] = target
        views.append(entry)
        return len(views) - 1

    v_pos = add_view(positions.tobytes(), 34962)
    v_nrm = add_view(normals.tobytes(), 34962)
    v_uv = add_view(uvs.tobytes(), 34962)
    v_idx = add_view(index_arr.tobytes(), 34963)
    v_alb = add_view(albedo_bytes)
    v_nimg = add_view(normal_bytes)
    v_orm = add_view(orm_bytes) if orm_bytes else None

    pmin = [float(x) for x in positions.min(axis=0)]
    pmax = [float(x) for x in positions.max(axis=0)]

    wrap = 10497 if step["tileable"] else 33071
    doc = {
        "asset": {"version": "2.0", "generator": "artpipe.terrain"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "terrain", "mesh": 0}],
        "meshes": [{
            "name": "terrain",
            "primitives": [{
                "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                "indices": 3,
                "material": 0,
            }],
        }],
        "materials": [{
            "name": "terrain_surface",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "metallicFactor": 0.0,
                "roughnessFactor": 0.9,
            },
            "normalTexture": {"index": 1},
        }],
        "textures": [
            {"sampler": 0, "source": 0},
            {"sampler": 0, "source": 1},
        ],
        "images": [
            {"bufferView": v_alb, "mimeType": "image/png"},
            {"bufferView": v_nimg, "mimeType": "image/png"},
        ],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": wrap, "wrapT": wrap}],
        "accessors": [
            {"bufferView": v_pos, "componentType": 5126, "count": int(positions.shape[0]),
             "type": "VEC3", "min": pmin, "max": pmax},
            {"bufferView": v_nrm, "componentType": 5126, "count": int(normals.shape[0]), "type": "VEC3"},
            {"bufferView": v_uv, "componentType": 5126, "count": int(uvs.shape[0]), "type": "VEC2"},
            {"bufferView": v_idx, "componentType": index_comp_type, "count": int(index_arr.size), "type": "SCALAR"},
        ],
        "bufferViews": views,
        "buffers": [{"byteLength": len(binary)}],
    }

    if step.get("mtoon"):
        from capabilities.modular.toon import apply
        mat = doc["materials"][0]
        mat["pbrMetallicRoughness"].setdefault("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
        apply(mat, step["mtoon"], doc)
    if orm_bytes:
        # Packed occlusion, roughness and metalness share one texture as in glTF.
        mat = doc["materials"][0]
        mat["pbrMetallicRoughness"].update(metallicRoughnessTexture={"index": 2}, metallicFactor=1.0,
                                           roughnessFactor=1.0)
        mat["occlusionTexture"] = {"index": 2}
        doc["textures"].append({"sampler": 0, "source": 2})
        doc["images"].append({"bufferView": v_orm, "mimeType": "image/png"})
    header = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode("utf-8")
    header += b" " * (-len(header) % 4)
    binary.extend(b"\0" * (-len(binary) % 4))

    out = dest / "terrain.glb"
    with out.open("wb") as stream:
        stream.write(struct.pack("<4sIII4s", b"glTF", 2, 28 + len(header) + len(binary), len(header), b"JSON"))
        stream.write(header)
        stream.write(struct.pack("<I4s", len(binary), b"BIN\0"))
        stream.write(binary)
    return int(positions.shape[0]), int(index_arr.size // 3)


def run(step, dest, resolve, render):
    del render
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(step["seed"]))
    size = int(step["size"])
    tileable = bool(step["tileable"])

    if "input" in step and step["input"]:
        src_path = resolve(step["input"])
        raw_h, src_mode, height_source = normalmap.load_height(src_path)
        if raw_h.shape != (size, size):
            resized = Image.fromarray(np.floor(raw_h * 65535.0 + 0.5).astype(np.uint16))
            resized = resized.resize((size, size), Image.Resampling.BILINEAR)
            base_height = np.asarray(resized, dtype=np.float64) / 65535.0
        else:
            base_height = raw_h
        source_info = {"mode": "input", "source_mode": src_mode, "height_source": height_source}
    else:
        base_height = _synthesize_height(step, rng)
        source_info = {"mode": "procedural", "octaves": int(step["octaves"]), "ridge": float(step["ridge"])}

    eroded, sediment = _hydraulic_erosion(
        base_height,
        int(step["hydraulic_iterations"]),
        float(step["erosion_strength"]),
        rng,
        tileable,
    )
    eroded = _thermal_erosion(
        eroded,
        int(step["thermal_iterations"]),
        float(step["talus_angle"]),
        float(step["world_size"]),
        float(step["height_scale"]),
        tileable,
    )

    slope_deg, world_normals = _slope_and_normals(
        eroded, float(step["world_size"]), float(step["height_scale"]), tileable
    )
    flow_acc, norm_flow = _d8_flow_accumulation(eroded, tileable)
    biome_rgb, flow_rgb, water_mask = _biome_masks(
        eroded,
        slope_deg,
        norm_flow,
        sediment,
        float(step["water_level"]),
        _snow_level(step),
        float(step["cliff_angle"]),
    )

    # Reuse normalmap.py for tangent-space normal derivation
    cell = float(step["world_size"]) / (size if tileable else size - 1)
    normal_strength = max(0.25, float(step["height_scale"]) / max(cell, 1e-6))
    tangent_normals = normalmap.height_to_normals(
        eroded,
        strength=normal_strength,
        convention=step["normal_convention"],
        kernel="scharr",
        tileable=tileable,
    )
    normal_rgb = normalmap.encode_normals(tangent_normals)

    mesh_albedo_u8, preview_u8 = _render_preview(
        eroded, world_normals, biome_rgb, flow_rgb
    )

    # Write raster maps
    height_u16 = np.floor(np.clip(eroded, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)
    Image.fromarray(height_u16).save(dest / "heightmap.png")
    Image.fromarray(normal_rgb, mode="RGB").save(dest / "normal.png")
    slope_u8 = np.floor(np.clip(slope_deg / 90.0, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(slope_u8, mode="L").save(dest / "slope.png")
    flow_u8 = np.floor(np.clip(flow_rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(flow_u8, mode="RGB").save(dest / "flow.png")
    biome_u8 = np.floor(np.clip(biome_rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(biome_u8, mode="RGB").save(dest / "biome.png")
    Image.fromarray(preview_u8, mode="RGB").save(dest / "preview.png")

    # Encode mesh albedo PNG in memory for embedding in terrain.glb
    import io
    alb_buf = io.BytesIO()
    if "albedo" in step:
        with Image.open(resolve(step["albedo"])) as image:
            if image.width != image.height:
                raise ValueError("Expected a square full-field albedo")
            albedo = image.convert("RGB")
    else:
        albedo = Image.fromarray(mesh_albedo_u8)
    albedo.save(alb_buf, format="PNG")
    surface = {}
    for key, mode in (("normal", "RGB"), ("orm", "RGB")):
        if key in step:
            # Layered detail maps replace the macro normal and fixed roughness on the mesh only.
            with Image.open(resolve(step[key])) as image:
                if image.size != albedo.size:
                    raise ValueError(f"{key} must match the albedo size")
                buf = io.BytesIO()
                image.convert(mode).save(buf, format="PNG")
                surface[key] = buf.getvalue()
    verts, tris = _write_terrain_glb(
        dest, eroded, world_normals, step, alb_buf.getvalue(),
        surface.get("normal") or (dest / "normal.png").read_bytes(), surface.get("orm"))

    h_min = float(eroded.min())
    h_max = float(eroded.max())
    x, z, columns, rows = step.get("chunk", [0, 0, 1, 1])
    width, depth = step["world_size"] / columns, step["world_size"] / rows
    report = {
        "schema": "artpipe.terrain.v1",
        "chunk": [x, z, columns, rows],
        "grid": cell,
        "mesh_step": step["mesh_step"],
        "pivot": [(x + .5 - columns/2)*width, 0, (z + .5 - rows/2)*depth],
        "material_ids": {"terrain": "terrain_surface"},
        "mesh_maps": {"albedo": "input" if "albedo" in step else "biome",
                      "normal": "input" if "normal" in step else "heightfield",
                      "orm": "input" if "orm" in step else None},
        "texels_per_meter": albedo.width / step["world_size"],
        "source": source_info,
        "size": [size, size],
        "world_size": float(step["world_size"]),
        "height_scale": float(step["height_scale"]),
        "tileable": tileable,
        "conventions": {
            "coordinate_system": "gltf_right_handed_y_up",
            "bounds_x": [-width / 2, width / 2],
            "bounds_y": [-float(step["skirt_depth"]), float(step["height_scale"])],
            "bounds_z": [-depth / 2, depth / 2],
            "heightmap": {"file": "heightmap.png", "format": "uint16_linear", "range": [0, 65535]},
            "normal": {"file": "normal.png", "space": "tangent", "convention": step["normal_convention"]},
            "biome_channels": {"r": "lowland", "g": "cliff", "b": "highland"},
            "flow_channels": {"r": "drainage_log", "g": "water_shore", "b": "erosion_sediment"},
        },
        "stats": {
            "height_min": round(h_min, 6),
            "height_max": round(h_max, 6),
            "relief": round(h_max - h_min, 6),
            "height_mean": round(float(eroded.mean()), 6),
            "slope_mean_deg": round(float(slope_deg.mean()), 3),
            "slope_max_deg": round(float(slope_deg.max()), 3),
            "flow_max_cells": round(float(flow_acc.max()), 2),
            "water_fraction": round(float((water_mask > 0.5).mean()), 5),
            "biome_fractions": {
                "lowland": round(float(biome_rgb[:, :, 0].mean()), 5),
                "cliff": round(float(biome_rgb[:, :, 1].mean()), 5),
                "highland": round(float(biome_rgb[:, :, 2].mean()), 5),
            },
            "erosion_mean_abs_delta": round(float(np.abs(sediment).mean()), 6),
            "mesh_vertices": verts,
            "mesh_triangles": tris,
        },
        "files": {
            "heightmap": "heightmap.png",
            "normal": "normal.png",
            "slope": "slope.png",
            "flow": "flow.png",
            "biome": "biome.png",
            "mesh": "terrain.glb",
            "preview": "preview.png",
        },
    }
    if "layers" in step:
        report["layers"] = _write_layers(dest, step["layers"], eroded, slope_deg, norm_flow)
        report["conventions"]["layers"] = {
            "order": "base to top", "weights": "linear uint8, sum 255",
            "axes": "top-left, right +X, down +Z", "size_m": [step["world_size"]] * 2,
        }
    primary = dest / "terrain.json"
    primary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return dest / "terrain.glb"


def measure(step, path):
    dest = Path(path).parent
    report = json.loads((dest / "terrain.json").read_text(encoding="utf-8"))
    with Image.open(dest / "heightmap.png") as img:
        arr = np.asarray(img, dtype=np.float64)
    height_finite = bool(arr.size > 0 and np.all(np.isfinite(arr)))

    result = dict(height_finite=height_finite, relief=float(report["stats"]["relief"]), layers_valid=True)
    if "layers" in step:
        weights = np.zeros(arr.shape, dtype=np.uint32)
        for row in step["layers"]:
            with Image.open(dest / "masks" / (row["id"] + ".png")) as mask:
                if mask.mode != "L" or mask.size != tuple(report["size"]):
                    return dict(result, layers_valid=False)
                weights += np.asarray(mask)
        result["layers_valid"] = bool(np.all(weights == 255))
    return result

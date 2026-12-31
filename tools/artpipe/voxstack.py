"""Voxelize and Z-slice GLB or MagicaVoxel .vox models into 2.5D sprite stacks."""

import json
import math
from pathlib import Path
import struct

import pixelize

FIELDS = (
    "input size slices pitch pivot fit margin fill_interior shading "
    "palette colors outline export_vox preview preview_angles preview_scale preview_squash"
)
REQUIRED = "input"
DEFAULTS = {
    "size": 32,
    "slices": 16,
    "pitch": 1.0,
    "pivot": [0.5, 0.5],
    "fit": "fill",
    "margin": 1,
    "fill_interior": True,
    "shading": "auto",
    "export_vox": False,
    "preview": True,
    "preview_angles": [0, 45, 90, 135, 180, 225, 270, 315],
    "preview_scale": 4,
    "preview_squash": 1.0,
}

FITS = ("fill", "cubic")
SHADINGS = ("auto", "lit", "unlit")
_ALLOWED_KEYS = frozenset(FIELDS.split()) | {"id", "kind", "seed"}

# Standard MagicaVoxel default 256-entry palette (ABGR uint32, index 1..255 at slots 0..254).
_DEFAULT_VOX_PALETTE_HEX = (
    0xFFFFFFFF, 0xFFFFFFCC, 0xFFFFFF99, 0xFFFFFF66, 0xFFFFFF33, 0xFFFFFF00, 0xFFFFCCFF, 0xFFFFCCCC,
    0xFFFFCC99, 0xFFFFCC66, 0xFFFFCC33, 0xFFFFCC00, 0xFFFF99FF, 0xFFFF99CC, 0xFFFF9999, 0xFFFF9966,
    0xFFFF9933, 0xFFFF9900, 0xFFFF66FF, 0xFFFF66CC, 0xFFFF6699, 0xFFFF6666, 0xFFFF6633, 0xFFFF6600,
    0xFFFF33FF, 0xFFFF33CC, 0xFFFF3399, 0xFFFF3366, 0xFFFF3333, 0xFFFF3300, 0xFFFF00FF, 0xFFFF00CC,
    0xFFFF0099, 0xFFFF0066, 0xFFFF0033, 0xFFFF0000, 0xFFCCFFFF, 0xFFCCFFCC, 0xFFCCFF99, 0xFFCCFF66,
    0xFFCCFF33, 0xFFCCFF00, 0xFFCCCCFF, 0xFFCCCCCC, 0xFFCCCC99, 0xFFCCCC66, 0xFFCCCC33, 0xFFCCCC00,
    0xFFCC99FF, 0xFFCC99CC, 0xFFCC9999, 0xFFCC9966, 0xFFCC9933, 0xFFCC9900, 0xFFCC66FF, 0xFFCC66CC,
    0xFFCC6699, 0xFFCC6666, 0xFFCC6633, 0xFFCC6600, 0xFFCC33FF, 0xFFCC33CC, 0xFFCC3399, 0xFFCC3366,
    0xFFCC3333, 0xFFCC3300, 0xFFCC00FF, 0xFFCC00CC, 0xFFCC0099, 0xFFCC0066, 0xFFCC0033, 0xFFCC0000,
    0xFF99FFFF, 0xFF99FFCC, 0xFF99FF99, 0xFF99FF66, 0xFF99FF33, 0xFF99FF00, 0xFF99CCFF, 0xFF99CCCC,
    0xFF99CC99, 0xFF99CC66, 0xFF99CC33, 0xFF99CC00, 0xFF9999FF, 0xFF9999CC, 0xFF999999, 0xFF999966,
    0xFF999933, 0xFF999900, 0xFF9966FF, 0xFF9966CC, 0xFF996699, 0xFF996666, 0xFF996633, 0xFF996600,
    0xFF9933FF, 0xFF9933CC, 0xFF993399, 0xFF993366, 0xFF993333, 0xFF993300, 0xFF9900FF, 0xFF9900CC,
    0xFF990099, 0xFF990066, 0xFF990033, 0xFF990000, 0xFF66FFFF, 0xFF66FFCC, 0xFF66FF99, 0xFF66FF66,
    0xFF66FF33, 0xFF66FF00, 0xFF66CCFF, 0xFF66CCCC, 0xFF66CC99, 0xFF66CC66, 0xFF66CC33, 0xFF66CC00,
    0xFF6699FF, 0xFF6699CC, 0xFF669999, 0xFF669966, 0xFF669933, 0xFF669900, 0xFF6666FF, 0xFF6666CC,
    0xFF666699, 0xFF666666, 0xFF666633, 0xFF666600, 0xFF6633FF, 0xFF6633CC, 0xFF663399, 0xFF663366,
    0xFF663333, 0xFF663300, 0xFF6600FF, 0xFF6600CC, 0xFF660099, 0xFF660066, 0xFF660033, 0xFF660000,
    0xFF33FFFF, 0xFF33FFCC, 0xFF33FF99, 0xFF33FF66, 0xFF33FF33, 0xFF33FF00, 0xFF33CCFF, 0xFF33CCCC,
    0xFF33CC99, 0xFF33CC66, 0xFF33CC33, 0xFF33CC00, 0xFF3399FF, 0xFF3399CC, 0xFF339999, 0xFF339966,
    0xFF339933, 0xFF339900, 0xFF3366FF, 0xFF3366CC, 0xFF336699, 0xFF336666, 0xFF336633, 0xFF336600,
    0xFF3333FF, 0xFF3333CC, 0xFF333399, 0xFF333366, 0xFF333333, 0xFF333300, 0xFF3300FF, 0xFF3300CC,
    0xFF330099, 0xFF330066, 0xFF330033, 0xFF330000, 0xFF00FFFF, 0xFF00FFCC, 0xFF00FF99, 0xFF00FF66,
    0xFF00FF33, 0xFF00FF00, 0xFF00CCFF, 0xFF00CCCC, 0xFF00CC99, 0xFF00CC66, 0xFF00CC33, 0xFF00CC00,
    0xFF0099FF, 0xFF0099CC, 0xFF009999, 0xFF009966, 0xFF009933, 0xFF009900, 0xFF0066FF, 0xFF0066CC,
    0xFF006699, 0xFF006666, 0xFF006633, 0xFF006600, 0xFF0033FF, 0xFF0033CC, 0xFF003399, 0xFF003366,
    0xFF003333, 0xFF003300, 0xFF0000FF, 0xFF0000CC, 0xFF000099, 0xFF000066, 0xFF000033, 0xFFEE0000,
    0xFFDD0000, 0xFFBB0000, 0xFFAA0000, 0xFF880000, 0xFF770000, 0xFF550000, 0xFF440000, 0xFF220000,
    0xFF110000, 0xFF00EE00, 0xFF00DD00, 0xFF00BB00, 0xFF00AA00, 0xFF008800, 0xFF007700, 0xFF005500,
    0xFF004400, 0xFF002200, 0xFF001100, 0xFF0000EE, 0xFF0000DD, 0xFF0000BB, 0xFF0000AA, 0xFF000088,
    0xFF000077, 0xFF000055, 0xFF000044, 0xFF000022, 0xFF000011, 0xFFEEEEEE, 0xFFDDDDDD, 0xFFBBBBBB,
    0xFFAAAAAA, 0xFF888888, 0xFF777777, 0xFF555555, 0xFF444444, 0xFF222222, 0xFF111111, 0x00000000,
)


def _is_int(value):
    return type(value) is int


def _is_num(value):
    return type(value) in (int, float) and math.isfinite(value)


def _parse(job):
    if not isinstance(job, dict):
        raise ValueError("voxstack job must be a mapping")
    extras = sorted(set(job) - _ALLOWED_KEYS)
    if extras:
        raise ValueError(f"unsupported voxstack keys: {extras}")

    seed = job.get("seed", 42)
    if not _is_int(seed) or not 0 <= seed < 2**63:
        raise ValueError("seed must be a nonnegative 63-bit integer")

    size_set = "size" in job and job["size"] is not None
    raw_size = job.get("size", DEFAULTS["size"]) if size_set else DEFAULTS["size"]
    if _is_int(raw_size):
        if not 4 <= raw_size <= 256:
            raise ValueError("size must be an integer in 4..256 or [width, height]")
        slice_w = slice_h = raw_size
    elif (
        isinstance(raw_size, list)
        and len(raw_size) == 2
        and all(_is_int(v) and 4 <= v <= 256 for v in raw_size)
    ):
        slice_w, slice_h = raw_size[0], raw_size[1]
    else:
        raise ValueError("size must be an integer in 4..256 or [width, height]")

    slices_set = "slices" in job and job["slices"] is not None
    slices = job.get("slices", DEFAULTS["slices"]) if slices_set else DEFAULTS["slices"]
    if not _is_int(slices) or not 1 <= slices <= 256:
        raise ValueError("slices must be an integer in 1..256")

    pitch = job.get("pitch", DEFAULTS["pitch"])
    if not _is_num(pitch) or not 0.25 <= float(pitch) <= 16.0:
        raise ValueError("pitch must be a number in 0.25..16")
    pitch = float(pitch)

    pivot = job.get("pivot", DEFAULTS["pivot"])
    if not isinstance(pivot, list) or len(pivot) != 2 or not all(_is_num(v) and 0.0 <= float(v) <= 1.0 for v in pivot):
        raise ValueError("pivot must be a normalized [x, y] pair in 0..1")
    pivot = [float(pivot[0]), float(pivot[1])]

    fit = job.get("fit", DEFAULTS["fit"])
    if not isinstance(fit, str) or fit not in FITS:
        raise ValueError(f"fit must be one of {list(FITS)}")

    margin = job.get("margin", DEFAULTS["margin"])
    if not _is_int(margin) or not 0 <= margin <= 16:
        raise ValueError("margin must be an integer in 0..16")
    if size_set and (slice_w - 2 * margin < 2 or slice_h - 2 * margin < 2):
        raise ValueError("margin leaves less than 2 pixels inside slice size")
    if not size_set and (slice_w - 2 * margin < 2 or slice_h - 2 * margin < 2):
        raise ValueError("margin leaves less than 2 pixels inside slice size")

    fill_interior = job.get("fill_interior", DEFAULTS["fill_interior"])
    if type(fill_interior) is not bool:
        raise ValueError("fill_interior must be a boolean")

    shading = job.get("shading", DEFAULTS["shading"])
    if not isinstance(shading, str) or shading not in SHADINGS:
        raise ValueError(f"shading must be one of {list(SHADINGS)}")

    has_palette = "palette" in job and job["palette"] is not None
    has_colors = "colors" in job and job["colors"] is not None
    if has_palette and has_colors:
        raise ValueError("use palette or colors, not both")

    palette_list = None
    palette_path = None
    if has_palette:
        raw_pal = job["palette"]
        if isinstance(raw_pal, list):
            if not raw_pal or len(raw_pal) > 256:
                raise ValueError("palette list must contain 1..256 #rrggbb colors")
            palette_list = list(dict.fromkeys(pixelize._parse_hex(c, "palette entry") for c in raw_pal))
        elif isinstance(raw_pal, str) and raw_pal.strip():
            palette_path = raw_pal
        else:
            raise ValueError("palette must be a nonempty list of #rrggbb colors or a file path")

    colors = None
    if has_colors:
        colors = job["colors"]
        if not _is_int(colors) or not 1 <= colors <= 256:
            raise ValueError("colors must be an integer in 1..256")

    outline = job.get("outline")
    if outline is not None:
        outline = pixelize._parse_hex(outline, "outline")

    export_vox = job.get("export_vox", DEFAULTS["export_vox"])
    if type(export_vox) is not bool:
        raise ValueError("export_vox must be a boolean")

    preview = job.get("preview", DEFAULTS["preview"])
    if type(preview) is not bool:
        raise ValueError("preview must be a boolean")

    raw_angles = job.get("preview_angles", DEFAULTS["preview_angles"])
    if (
        not isinstance(raw_angles, list)
        or not 1 <= len(raw_angles) <= 36
        or not all(_is_num(a) for a in raw_angles)
    ):
        raise ValueError("preview_angles must be a list of 1..36 finite numbers")
    preview_angles = [float(a) for a in raw_angles]

    preview_scale = job.get("preview_scale", DEFAULTS["preview_scale"])
    if not _is_int(preview_scale) or not 1 <= preview_scale <= 16:
        raise ValueError("preview_scale must be an integer in 1..16")

    preview_squash = job.get("preview_squash", DEFAULTS["preview_squash"])
    if not _is_num(preview_squash) or not 0.1 <= float(preview_squash) <= 1.0:
        raise ValueError("preview_squash must be a number in 0.1..1.0")
    preview_squash = float(preview_squash)

    return {
        "seed": seed,
        "size_set": size_set,
        "slice_w": slice_w,
        "slice_h": slice_h,
        "slices_set": slices_set,
        "slices": slices,
        "pitch": pitch,
        "pivot": pivot,
        "fit": fit,
        "margin": margin,
        "fill_interior": fill_interior,
        "shading": shading,
        "palette_list": palette_list,
        "palette_path": palette_path,
        "colors": colors,
        "outline": outline,
        "export_vox": export_vox,
        "preview": preview,
        "preview_angles": preview_angles,
        "preview_scale": preview_scale,
        "preview_squash": preview_squash,
    }


def validate(job):
    """Stdlib-only preflight validation called during planning and execution."""
    _parse(job)


def check_vox_header(path):
    """Stdlib-only preflight header check for MagicaVoxel .vox files."""
    p = Path(path)
    with p.open("rb") as f:
        header = f.read(20)
    if len(header) < 20 or header[:4] != b"VOX ":
        raise ValueError(f"invalid MagicaVoxel .vox header in {p.name}")
    version = struct.unpack_from("<I", header, 4)[0]
    if version < 150:
        raise ValueError(f"unsupported MagicaVoxel .vox version {version} in {p.name}")
    if header[8:12] != b"MAIN":
        raise ValueError(f"missing MAIN chunk in {p.name}")
    return version


def _read_vox_string(buf, pos):
    if pos + 4 > len(buf):
        raise ValueError("truncated .vox string length")
    length = struct.unpack_from("<i", buf, pos)[0]
    pos += 4
    if length < 0 or pos + length > len(buf):
        raise ValueError("invalid .vox string length")
    return buf[pos : pos + length].decode("utf-8", errors="replace"), pos + length


def _read_vox_dict(buf, pos):
    if pos + 4 > len(buf):
        raise ValueError("truncated .vox dict count")
    count = struct.unpack_from("<i", buf, pos)[0]
    pos += 4
    if count < 0:
        raise ValueError("invalid .vox dict count")
    result = {}
    for _ in range(count):
        key, pos = _read_vox_string(buf, pos)
        val, pos = _read_vox_string(buf, pos)
        result[key] = val
    return result, pos


def _decode_vox_rotation(rot_byte):
    """Decode MagicaVoxel packed 1-byte orthonormal 3x3 rotation matrix."""
    i0 = rot_byte & 3
    i1 = (rot_byte >> 2) & 3
    if i0 > 2 or i1 > 2 or i0 == i1:
        return ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    i2 = 3 - i0 - i1
    s0 = -1 if (rot_byte >> 4) & 1 else 1
    s1 = -1 if (rot_byte >> 5) & 1 else 1
    s2 = -1 if (rot_byte >> 6) & 1 else 1
    rows = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    rows[0][i0] = s0
    rows[1][i1] = s1
    rows[2][i2] = s2
    return (tuple(rows[0]), tuple(rows[1]), tuple(rows[2]))


def _mat3_mul(a, b):
    return tuple(
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
        for i in range(3)
    )


def _mat3_vec(m, v):
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def _default_vox_palette():
    import numpy as np

    pal = np.zeros((256, 4), dtype=np.uint8)
    for i, abgr in enumerate(_DEFAULT_VOX_PALETTE_HEX[:255], start=1):
        pal[i] = (
            abgr & 0xFF,
            (abgr >> 8) & 0xFF,
            (abgr >> 16) & 0xFF,
            (abgr >> 24) & 0xFF,
        )
    return pal


def read_vox(path):
    """Read a MagicaVoxel .vox file into a (D, H, W, 4) uint8 RGBA volume (Z-up, row 0 = +Y)."""
    import numpy as np

    p = Path(path)
    data = p.read_bytes()
    if len(data) < 20 or data[:4] != b"VOX ":
        raise ValueError(f"invalid MagicaVoxel .vox header in {p.name}")
    version = struct.unpack_from("<I", data, 4)[0]
    if version < 150:
        raise ValueError(f"unsupported MagicaVoxel .vox version {version}")
    if data[8:12] != b"MAIN":
        raise ValueError("missing MAIN chunk in .vox file")
    main_content, main_children = struct.unpack_from("<II", data, 12)
    cursor = 20 + main_content
    end = min(len(data), cursor + main_children)

    models = []  # [(size_xyz, xyzi_array)]
    pending_size = None
    palette = _default_vox_palette()
    nodes = {}  # node_id -> (kind, data)

    while cursor + 12 <= end:
        cid = data[cursor : cursor + 4]
        c_size, ch_size = struct.unpack_from("<II", data, cursor + 4)
        c_start = cursor + 12
        c_end = c_start + c_size
        if c_end > end:
            raise ValueError(f"truncated .vox chunk {cid!r}")
        chunk = data[c_start:c_end]

        if cid == b"SIZE":
            if c_size < 12:
                raise ValueError("truncated SIZE chunk")
            pending_size = struct.unpack_from("<III", chunk, 0)
        elif cid == b"XYZI":
            if c_size < 4 or pending_size is None:
                raise ValueError("invalid or out-of-order XYZI chunk")
            n_vox = struct.unpack_from("<I", chunk, 0)[0]
            if 4 + n_vox * 4 > c_size:
                raise ValueError("truncated XYZI voxel payload")
            arr = np.frombuffer(chunk, dtype=np.uint8, count=n_vox * 4, offset=4).reshape((n_vox, 4)).copy()
            models.append((pending_size, arr))
            pending_size = None
        elif cid == b"RGBA":
            if c_size < 1024:
                raise ValueError("truncated RGBA palette chunk")
            raw_pal = np.frombuffer(chunk, dtype=np.uint8, count=1024).reshape((256, 4))
            palette = np.zeros((256, 4), dtype=np.uint8)
            # MagicaVoxel maps RGBA chunk slot i (0..254) -> color index i + 1.
            palette[1:256] = raw_pal[:255]
        elif cid == b"nTRN":
            node_id = struct.unpack_from("<i", chunk, 0)[0]
            _, pos = _read_vox_dict(chunk, 4)
            child_id, _, _, num_frames = struct.unpack_from("<iiii", chunk, pos)
            pos += 16
            frame = {}
            if num_frames > 0:
                frame, _ = _read_vox_dict(chunk, pos)
            rot = _decode_vox_rotation(int(frame["_r"])) if "_r" in frame else ((1, 0, 0), (0, 1, 0), (0, 0, 1))
            trans = tuple(int(x) for x in frame["_t"].split()) if "_t" in frame else (0, 0, 0)
            if len(trans) != 3:
                trans = (0, 0, 0)
            nodes[node_id] = ("nTRN", (child_id, rot, trans))
        elif cid == b"nGRP":
            node_id = struct.unpack_from("<i", chunk, 0)[0]
            _, pos = _read_vox_dict(chunk, 4)
            num_children = struct.unpack_from("<i", chunk, pos)[0]
            pos += 4
            children = list(struct.unpack_from(f"<{num_children}i", chunk, pos))
            nodes[node_id] = ("nGRP", children)
        elif cid == b"nSHP":
            node_id = struct.unpack_from("<i", chunk, 0)[0]
            _, pos = _read_vox_dict(chunk, 4)
            num_models = struct.unpack_from("<i", chunk, pos)[0]
            pos += 4
            model_ids = []
            for _ in range(num_models):
                mid = struct.unpack_from("<i", chunk, pos)[0]
                pos += 4
                _, pos = _read_vox_dict(chunk, pos)
                model_ids.append(mid)
            nodes[node_id] = ("nSHP", model_ids)

        cursor = c_end + ch_size

    if not models:
        raise ValueError(f"no voxel models found in {p.name}")

    if len(models) == 1 and not nodes:
        (sx, sy, sz), xyzi = models[0]
        if min(sx, sy, sz) < 1:
            raise ValueError("invalid zero model dimension in .vox file")
        vol = np.zeros((sz, sy, sx, 4), dtype=np.uint8)
        valid = (
            (xyzi[:, 0] < sx)
            & (xyzi[:, 1] < sy)
            & (xyzi[:, 2] < sz)
            & (xyzi[:, 3] > 0)
        )
        vox = xyzi[valid]
        if len(vox) == 0:
            raise ValueError(f"empty voxel model in {p.name}")
        colors = palette[vox[:, 3]].copy()
        colors[:, 3] = 255
        vol[vox[:, 2], (sy - 1) - vox[:, 1], vox[:, 0]] = colors
        return vol, {"version": version, "models": 1, "native_size": [int(sx), int(sy), int(sz)]}

    # Compose multi-model scene graph (or transformed single-model scene graph).
    placements = []
    ident = ((1, 0, 0), (0, 1, 0), (0, 0, 1))

    def walk(nid, cur_rot, cur_trans, depth=0):
        if depth > 64 or nid not in nodes:
            return
        kind, payload = nodes[nid]
        if kind == "nTRN":
            child_id, rot, trans = payload
            next_trans = tuple(cur_trans[i] + _mat3_vec(cur_rot, trans)[i] for i in range(3))
            next_rot = _mat3_mul(cur_rot, rot)
            walk(child_id, next_rot, next_trans, depth + 1)
        elif kind == "nGRP":
            for cid in payload:
                walk(cid, cur_rot, cur_trans, depth + 1)
        elif kind == "nSHP":
            for mid in payload:
                if 0 <= mid < len(models):
                    placements.append((mid, cur_rot, cur_trans))

    if 0 in nodes:
        walk(0, ident, (0, 0, 0))
    if not placements:
        placements = [(0, ident, (0, 0, 0))]

    all_pts = []
    all_cols = []
    for mid, rot, trans in placements:
        (sx, sy, sz), xyzi = models[mid]
        valid = (xyzi[:, 0] < sx) & (xyzi[:, 1] < sy) & (xyzi[:, 2] < sz) & (xyzi[:, 3] > 0)
        vox = xyzi[valid]
        if len(vox) == 0:
            continue
        pts = vox[:, :3].astype(np.int32)
        center = np.array([sx // 2, sy // 2, sz // 2], dtype=np.int32)
        rmat = np.array(rot, dtype=np.int32)
        world = (pts - center) @ rmat.T + np.array(trans, dtype=np.int32)
        cols = palette[vox[:, 3]].copy()
        cols[:, 3] = 255
        all_pts.append(world)
        all_cols.append(cols)

    if not all_pts:
        raise ValueError(f"empty voxel scene in {p.name}")

    coords = np.concatenate(all_pts, axis=0)
    cols = np.concatenate(all_cols, axis=0)
    lo = coords.min(axis=0)
    hi = coords.max(axis=0)
    dims = (hi - lo + 1).tolist()
    sx, sy, sz = int(dims[0]), int(dims[1]), int(dims[2])
    if max(sx, sy, sz) > 512:
        raise ValueError(f".vox scene bounds {dims} exceed supported 512 limit")
    rel = coords - lo
    vol = np.zeros((sz, sy, sx, 4), dtype=np.uint8)
    vol[rel[:, 2], (sy - 1) - rel[:, 1], rel[:, 0]] = cols
    return vol, {"version": version, "models": len(models), "native_size": [sx, sy, sz]}


def _vox_chunk(cid, content=b"", children=b""):
    return cid + struct.pack("<II", len(content), len(children)) + content + children


def write_vox(path, rgba_volume, seed=42):
    """Write a (D, H, W, 4) uint8 RGBA voxel volume to a MagicaVoxel v150 .vox file."""
    import numpy as np

    vol = np.asarray(rgba_volume, dtype=np.uint8)
    if vol.ndim != 4 or vol.shape[3] != 4:
        raise ValueError("expected (D, H, W, 4) uint8 voxel volume")
    sz, sy, sx = vol.shape[:3]
    if not (1 <= sx <= 256 and 1 <= sy <= 256 and 1 <= sz <= 256):
        raise ValueError(f"MagicaVoxel .vox supports dimensions up to 256x256x256, got {sx}x{sy}x{sz}")

    occ = vol[:, :, :, 3] >= 128
    if not np.any(occ):
        raise ValueError("cannot export empty voxel volume to .vox")

    zs, ys, xs = np.nonzero(occ)
    rgb = vol[zs, ys, xs, :3]
    packed = (
        (rgb[:, 0].astype(np.int32) << 16)
        | (rgb[:, 1].astype(np.int32) << 8)
        | rgb[:, 2].astype(np.int32)
    )
    uniq, inv = np.unique(packed, return_inverse=True)

    if len(uniq) > 255:
        pal_rgb = pixelize.kmeans_oklab_palette(rgb, 255, seed=seed)
        flat_rgba = np.empty((1, len(rgb), 4), dtype=np.uint8)
        flat_rgba[0, :, :3] = rgb
        flat_rgba[0, :, 3] = 255
        q_rgb = pixelize.quantize_oklab(flat_rgba, pal_rgb)[0, :, :3]
        packed = (
            (q_rgb[:, 0].astype(np.int32) << 16)
            | (q_rgb[:, 1].astype(np.int32) << 8)
            | q_rgb[:, 2].astype(np.int32)
        )
        uniq, inv = np.unique(packed, return_inverse=True)

    pal_bytes = bytearray(1024)
    for i, code in enumerate(uniq.tolist()):
        off = i * 4
        pal_bytes[off] = (code >> 16) & 0xFF
        pal_bytes[off + 1] = (code >> 8) & 0xFF
        pal_bytes[off + 2] = code & 0xFF
        pal_bytes[off + 3] = 255
    # Slot 255 stays (0, 0, 0, 0) per MagicaVoxel convention.

    vx = xs.astype(np.uint8)
    vy = ((sy - 1) - ys).astype(np.uint8)
    vz = zs.astype(np.uint8)
    ci = (inv + 1).astype(np.uint8)
    xyzi = np.stack((vx, vy, vz, ci), axis=-1)

    size_chunk = _vox_chunk(b"SIZE", struct.pack("<III", sx, sy, sz))
    xyzi_chunk = _vox_chunk(b"XYZI", struct.pack("<I", len(xyzi)) + xyzi.tobytes())
    rgba_chunk = _vox_chunk(b"RGBA", bytes(pal_bytes))
    main_chunk = _vox_chunk(b"MAIN", b"", size_chunk + xyzi_chunk + rgba_chunk)

    out = Path(path)
    out.write_bytes(b"VOX " + struct.pack("<I", 150) + main_chunk)
    return {"path": out.name, "size": [sx, sy, sz], "voxels": int(len(xyzi)), "palette_colors": int(len(uniq))}


def _shrink_volume(vol, size):
    """Let each new voxel take the filled source voxel nearest to its middle, if a wall of one voxel would fill it."""
    import numpy as np

    where = np.nonzero(vol[:, :, :, 3] >= 128)
    ratio = [have / want for have, want in zip(vol.shape, size)]
    cell = [np.minimum(((w + 0.5) / r).astype(np.int64), n - 1) for w, r, n in zip(where, ratio, size)]
    off = sum(((w + 0.5) / r - c - 0.5) ** 2 for w, r, c in zip(where, ratio, cell))
    flat = np.ravel_multi_index(cell, size)
    order = np.lexsort((off, flat))
    ids, first, count = np.unique(flat[order], return_index=True, return_counts=True)
    keep = count >= 0.5 * np.prod(ratio) / max(ratio)
    best = order[first[keep]]
    out = np.zeros((*size, 4), dtype=np.uint8)
    out[np.unravel_index(ids[keep], size)] = vol[tuple(w[best] for w in where)]
    return out


def _one_coloured(vol):
    """Whether one colour covers most of the surface, so that without shading only an outline would show."""
    import numpy as np

    occ = np.pad(vol[:, :, :, 3] >= 128, 1)
    inner = occ[1:-1, 1:-1, 1:-1].copy()
    for axis in range(3):
        for step in (-1, 1):
            inner &= np.roll(occ, step, axis)[1:-1, 1:-1, 1:-1]
    shell = vol[(vol[:, :, :, 3] >= 128) & ~inner][:, :3]
    return len(shell) > 0 and np.unique(shell, axis=0, return_counts=True)[1].max() > 0.6 * len(shell)


def _resample_volume(vol, target_d, target_h, target_w, margin=0, fit="fill"):
    """Resample a (D, H, W, 4) voxel volume. Enlarging repeats voxels, shrinking keeps thin walls closed."""
    import numpy as np

    sd, sh, sw = vol.shape[:3]
    if (sd, sh, sw) == (target_d, target_h, target_w) and margin == 0:
        return vol.copy()

    eff_w = max(1, target_w - 2 * margin)
    eff_h = max(1, target_h - 2 * margin)
    out = np.zeros((target_d, target_h, target_w, 4), dtype=np.uint8)

    if fit == "cubic":
        scale = min(eff_w / sw, eff_h / sh, target_d / sd)
        nw = max(1, min(eff_w, int(round(sw * scale))))
        nh = max(1, min(eff_h, int(round(sh * scale))))
        nd = max(1, min(target_d, int(round(sd * scale))))
    else:
        scale_xy = min(eff_w / sw, eff_h / sh)
        nw = max(1, min(eff_w, int(round(sw * scale_xy))))
        nh = max(1, min(eff_h, int(round(sh * scale_xy))))
        nd = target_d

    sampled = vol
    for axis, size in enumerate((nd, nh, nw)):
        have = vol.shape[axis]
        if size >= have:
            pick = np.clip(np.floor((np.arange(size) + 0.5) * have / size).astype(np.int32), 0, have - 1)
            sampled = np.take(sampled, pick, axis=axis)
    if sampled.shape[:3] != (nd, nh, nw):
        sampled = _shrink_volume(sampled, (nd, nh, nw))
    ox = (target_w - nw) // 2
    oy = (target_h - nh) // 2
    out[:nd, oy : oy + nh, ox : ox + nw] = sampled
    return out


def _shade_vox_volume(vol):
    """Apply soft 3D voxel ambient occlusion and height shading to an unlit RGBA volume."""
    import numpy as np

    occ = vol[:, :, :, 3] >= 128
    d, h, w = occ.shape
    padded = np.pad(occ.astype(np.float32), 1, mode="constant", constant_values=0.0)
    neigh = np.zeros((d, h, w), dtype=np.float32)
    weight_sum = 0.0
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                dist2 = dx * dx + dy * dy + dz * dz
                weight = (1.5 if dz > 0 else (1.0 if dz == 0 else 0.35)) / dist2
                neigh += weight * padded[1 + dz : 1 + dz + d, 1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
                weight_sum += weight
    ao = np.clip(1.0 - 0.42 * (neigh / max(weight_sum, 1e-6)), 0.6, 1.0)
    z_grad = np.linspace(0.88, 1.06, d, dtype=np.float32)[:, None, None] if d > 1 else np.ones((1, 1, 1), dtype=np.float32)
    factor = (ao * z_grad)[:, :, :, None]

    c = vol[:, :, :, :3].astype(np.float32) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))
    lit = np.clip(lin * factor, 0.0, 1.0)
    srgb = np.where(lit <= 0.0031308, 12.92 * lit, 1.055 * np.power(lit, 1.0 / 2.4) - 0.055)
    out = np.zeros_like(vol)
    out[:, :, :, :3] = np.floor(np.clip(srgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    out[occ, 3] = 255
    out[~occ] = 0
    return out


def render_stack_angle(volume, angle_deg, *, pitch=1.0, pivot=(0.5, 0.5), squash=1.0, scale=1):
    """Render a (D, H, W, 4) sprite stack at angle_deg in Pillow as a 2.5D engine would."""
    from PIL import Image

    d, h, w = volume.shape[:3]
    px = float(pivot[0]) * w
    py = float(pivot[1]) * h
    half_span = math.ceil(max(px, w - px, py, h - py))
    rot_size = int(math.ceil(2.0 * half_span * math.sqrt(2.0))) + 2
    if rot_size % 2:
        rot_size += 1
    rot_h = max(1, int(round(rot_size * squash)))
    stack_rise = int(math.ceil((d - 1) * pitch)) if d > 1 else 0

    pad = 2
    panel_w = rot_size + 2 * pad
    panel_h = rot_h + stack_rise + 2 * pad
    canvas = Image.new("RGBA", (panel_w, panel_h), (0, 0, 0, 0))
    base_y = panel_h - pad - rot_h

    paste_x = rot_size // 2 - int(round(px))
    paste_y = rot_size // 2 - int(round(py))

    for iz in range(d):
        sl = volume[iz]
        if not (sl[:, :, 3] > 0).any():
            continue
        slice_im = Image.fromarray(sl, mode="RGBA")
        centered = Image.new("RGBA", (rot_size, rot_size), (0, 0, 0, 0))
        centered.paste(slice_im, (paste_x, paste_y))
        rotated = centered.rotate(float(angle_deg), resample=Image.Resampling.NEAREST, expand=False)
        if rot_h != rot_size:
            rotated = rotated.resize((rot_size, rot_h), resample=Image.Resampling.NEAREST)

        y0 = int(round(iz * pitch))
        if pitch > 1.0 and iz < d - 1:
            y1 = max(y0, int(round((iz + 1) * pitch)) - 1)
        else:
            y1 = y0
        for step_y in range(y0, y1 + 1):
            canvas.alpha_composite(rotated, (pad, base_y - step_y))

    if scale > 1:
        canvas = canvas.resize((panel_w * scale, panel_h * scale), resample=Image.Resampling.NEAREST)
    return canvas


def _angle_slug(angle_deg):
    val = float(angle_deg) % 360.0
    if abs(val - round(val)) < 1e-6:
        return f"{int(round(val)) % 360:03d}"
    return f"{val:05.1f}".replace(".", "p")


def _render_previews(volume, dest, *, angles, pitch, pivot, squash, scale):
    from PIL import Image

    previews_dir = dest / "previews"
    previews_dir.mkdir(exist_ok=True)
    panels = []
    entries = []
    used_names = {}
    for idx, angle in enumerate(angles):
        im = render_stack_angle(volume, angle, pitch=pitch, pivot=pivot, squash=squash, scale=scale)
        slug = _angle_slug(angle)
        count = used_names.get(slug, 0)
        used_names[slug] = count + 1
        fname = f"angle_{slug}.png" if count == 0 else f"angle_{slug}_{idx:02d}.png"
        out = previews_dir / fname
        im.save(out, format="PNG")
        panels.append(im)
        entries.append({"angle": angle, "file": f"previews/{fname}"})

    pw, ph = panels[0].size
    gutter = max(2, 2 * scale) if len(panels) > 1 else 0
    sheet_w = pw * len(panels) + gutter * max(0, len(panels) - 1)
    sheet = Image.new("RGBA", (sheet_w, ph), (0, 0, 0, 0))
    for i, im in enumerate(panels):
        sheet.alpha_composite(im, (i * (pw + gutter), 0))
    sheet_path = dest / "preview.png"
    sheet.save(sheet_path, format="PNG")
    return {
        "sheet": sheet_path.name,
        "scale": scale,
        "squash": squash,
        "panel_size": {"w": pw, "h": ph},
        "angles": entries,
    }


def _apply_palette_and_outline(volume, *, palette_list, colors, outline, seed):
    import numpy as np

    d, h, w = volume.shape[:3]
    out = volume.copy()
    # Binarize alpha cleanly to 0 or 255 and zero transparent RGB.
    opaque_mask = out[:, :, :, 3] >= 128
    out[opaque_mask, 3] = 255
    out[~opaque_mask] = 0

    palette_hex = None
    enabled = palette_list is not None or colors is not None
    if enabled:
        strip = np.concatenate([out[iz] for iz in range(d)], axis=1)
        if palette_list is not None:
            pal_hex = list(dict.fromkeys(pixelize._parse_hex(c, "palette entry") for c in palette_list))
            pal_rgb = np.array([pixelize._hex_to_rgb(c) for c in pal_hex], dtype=np.uint8)
        else:
            fg = strip[strip[:, :, 3] == 255][:, :3]
            pal_rgb = pixelize.kmeans_oklab_palette(fg, colors, seed=seed)
            pal_hex = [pixelize._rgb_to_hex(c) for c in pal_rgb]
        quantized = pixelize.quantize_oklab(strip, pal_rgb)
        quantized[quantized[:, :, 3] == 0] = 0
        for iz in range(d):
            out[iz] = quantized[:, iz * w : (iz + 1) * w]
        palette_hex = pal_hex

    if outline is not None:
        for iz in range(d):
            if np.any(out[iz, :, :, 3] == 255):
                out[iz] = pixelize.add_outline(out[iz], outline)
                out[iz][out[iz, :, :, 3] == 0] = 0

    fg_after = out[out[:, :, :, 3] == 255][:, :3]
    packed = (
        (fg_after[:, 0].astype(np.int32) << 16)
        | (fg_after[:, 1].astype(np.int32) << 8)
        | fg_after[:, 2].astype(np.int32)
    )
    used_hex = [
        pixelize._rgb_to_hex(((int(k) >> 16) & 255, (int(k) >> 8) & 255, int(k) & 255))
        for k in np.unique(packed)
    ]
    return out, {
        "enabled": enabled,
        "palette": palette_hex,
        "colors_used": len(used_hex),
        "outline": outline,
    }


def voxstack(job, dest, resolve, render):
    """Voxelize/Z-slice a GLB (via Blender) or .vox into a horizontal strip, JSON, and previews."""
    import numpy as np
    from PIL import Image
    import spatial

    del render
    cfg = _parse(job)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    source = resolve(job["input"])
    ext = source.suffix.lower()

    if ext == ".glb":
        data = spatial.glb_info(source)
        if any("uri" in item and not str(item["uri"]).startswith("data:")
               for kind in ("images", "buffers") for item in data.get(kind, [])):
            raise ValueError("Provide a self-contained GLB with embedded resources")
        effective_shading = "lit" if cfg["shading"] == "auto" else cfg["shading"]
        blender_job = {
            "input": str(source),
            "slice_w": cfg["slice_w"],
            "slice_h": cfg["slice_h"],
            "slices": cfg["slices"],
            "fit": cfg["fit"],
            "margin": cfg["margin"],
            "fill_interior": cfg["fill_interior"],
            "shading": effective_shading,
        }
        job_file = dest / "voxstack_job.json"
        geo_file = dest / "geometry.json"
        vol_file = dest / "voxels.npy"
        spatial.write_json(job_file, blender_job)
        spatial.run_blender(dest, "voxstack_scene.py")
        if not vol_file.is_file() or not geo_file.is_file():
            raise RuntimeError(f"Blender voxelizer did not emit voxels. See {dest / 'blender.log'}")
        volume = np.load(vol_file)
        geo = json.loads(geo_file.read_text(encoding="utf-8"))
        for scratch in (job_file, geo_file, vol_file):
            if scratch.exists():
                scratch.unlink()
        source_meta = {
            "kind": "glb",
            "file": source.name,
            **geo,
        }
    elif ext == ".vox":
        raw_vol, vox_meta = read_vox(source)
        effective_shading = cfg["shading"]
        if effective_shading == "auto":
            effective_shading = "lit" if _one_coloured(raw_vol) else "unlit"
        if cfg["size_set"] or cfg["slices_set"]:
            target_w = cfg["slice_w"] if cfg["size_set"] else int(raw_vol.shape[2])
            target_h = cfg["slice_h"] if cfg["size_set"] else int(raw_vol.shape[1])
            target_d = cfg["slices"] if cfg["slices_set"] else int(raw_vol.shape[0])
            margin = cfg["margin"] if cfg["size_set"] else 0
            volume = _resample_volume(raw_vol, target_d, target_h, target_w, margin=margin, fit=cfg["fit"])
        else:
            volume = raw_vol
        if effective_shading == "lit":
            volume = _shade_vox_volume(volume)
        source_meta = {
            "kind": "vox",
            "file": source.name,
            **vox_meta,
            "occupied_voxels": int((volume[:, :, :, 3] >= 128).sum()),
        }
    else:
        raise ValueError(f"voxstack requires a .glb or .vox input, got {source.name}")

    palette_list = cfg["palette_list"]
    palette_source = "list" if palette_list is not None else ("auto" if cfg["colors"] is not None else None)
    if cfg["palette_path"] is not None:
        pal_file = resolve(cfg["palette_path"])
        palette_list = pixelize.load_palette_file(pal_file)
        palette_source = pal_file.name

    volume, pal_meta = _apply_palette_and_outline(
        volume,
        palette_list=palette_list,
        colors=cfg["colors"],
        outline=cfg["outline"],
        seed=cfg["seed"],
    )
    pal_meta["source"] = palette_source

    d, h, w = volume.shape[:3]
    slices_dir = dest / "slices"
    slices_dir.mkdir(exist_ok=True)
    slice_entries = []
    empty_slices = []
    for iz in range(d):
        sl = volume[iz]
        opaque_px = int((sl[:, :, 3] >= 128).sum())
        if opaque_px == 0:
            empty_slices.append(iz)
        fname = f"slices/{iz:04d}.png"
        Image.fromarray(sl, mode="RGBA").save(dest / fname, format="PNG")
        slice_entries.append({
            "index": iz,
            "file": fname,
            "x": iz * w,
            "y": 0,
            "w": w,
            "h": h,
            "opaque_pixels": opaque_px,
        })

    strip = np.concatenate([volume[iz] for iz in range(d)], axis=1)
    strip_path = dest / "strip.png"
    Image.fromarray(strip, mode="RGBA").save(strip_path, format="PNG")

    vox_out = None
    if cfg["export_vox"]:
        vox_out = write_vox(dest / "model.vox", volume, seed=cfg["seed"])

    preview_meta = None
    if cfg["preview"]:
        preview_meta = _render_previews(
            volume,
            dest,
            angles=cfg["preview_angles"],
            pitch=cfg["pitch"],
            pivot=cfg["pivot"],
            squash=cfg["preview_squash"],
            scale=cfg["preview_scale"],
        )

    meta = {
        "format": "artpipe.voxstack.v1",
        "strip": strip_path.name,
        "strip_size": {"w": int(w * d), "h": int(h)},
        "layout": "horizontal",
        "order": "bottom_to_top",
        "slice_size": {"w": int(w), "h": int(h)},
        "slice_count": int(d),
        "pitch": cfg["pitch"],
        "pivot": cfg["pivot"],
        "pivot_px": [round(cfg["pivot"][0] * w, 4), round(cfg["pivot"][1] * h, 4)],
        "fit": cfg["fit"],
        "margin": cfg["margin"],
        "fill_interior": cfg["fill_interior"],
        "shading": effective_shading,
        "source": source_meta,
        "voxels": {
            "occupied": int((volume[:, :, :, 3] >= 128).sum()),
            "non_empty_slices": int(d - len(empty_slices)),
            "empty_slices": empty_slices,
        },
        "slices": slice_entries,
        "palette_lock": pal_meta,
        "vox": vox_out,
        "preview": preview_meta,
        "seed": cfg["seed"],
    }
    (dest / "stack.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return strip_path

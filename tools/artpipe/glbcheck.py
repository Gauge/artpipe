"""Read-only GLB 2.0 inspection, self-containment, budget, and action-readiness check."""

from __future__ import annotations

import base64
import io
import json
import math
import struct
from pathlib import Path
from urllib.parse import unquote_to_bytes


FIELDS = "input max_triangles require_animation require_skin allow_open compare stl_scale"
REQUIRED = "input"

_ALLOWED_KEYS = set(FIELDS.split()) | {"id", "seed", "kind"}
_GLB_MAGIC = b"glTF"
_CHUNK_JSON = b"JSON"
_CHUNK_BIN = b"BIN\x00"

_COMPONENT_TYPES = {
    5120: ("BYTE", "<i1", 1),
    5121: ("UNSIGNED_BYTE", "<u1", 1),
    5122: ("SHORT", "<i2", 2),
    5123: ("UNSIGNED_SHORT", "<u2", 2),
    5125: ("UNSIGNED_INT", "<u4", 4),
    5126: ("FLOAT", "<f4", 4),
}

_ACCESSOR_TYPES = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}

_PRIMITIVE_MODES = {
    0: "POINTS",
    1: "LINES",
    2: "LINE_LOOP",
    3: "LINE_STRIP",
    4: "TRIANGLES",
    5: "TRIANGLE_STRIP",
    6: "TRIANGLE_FAN",
}

_INDEX_COMPONENT_TYPES = {5121, 5123, 5125}
_ANIM_TARGET_TYPES = {
    "translation": "VEC3",
    "rotation": "VEC4",
    "scale": "VEC3",
    "weights": "SCALAR",
}
_ANIM_INTERPOLATIONS = {"LINEAR", "STEP", "CUBICSPLINE"}
_EXACT_WORLD_VERT_LIMIT = 200_000


def validate(job: dict) -> None:
    """Lightweight preflight parameter validation; paths/references are checked by core."""
    if not isinstance(job, dict):
        raise ValueError("glbcheck step must be a JSON object")
    extras = set(job) - _ALLOWED_KEYS
    if extras:
        raise ValueError(f"glbcheck: unsupported keys {sorted(extras)}")
    if "input" in job and (not isinstance(job["input"], str) or not job["input"].strip()):
        raise ValueError("glbcheck: input must be a non-empty path string")
    if "max_triangles" in job and job["max_triangles"] is not None:
        mt = job["max_triangles"]
        if type(mt) is not int or mt <= 0:
            raise ValueError("glbcheck: max_triangles must be a positive integer")
    if "allow_open" in job and type(job["allow_open"]) is not bool:
        raise ValueError("glbcheck: allow_open must be a boolean")
    if "require_animation" in job:
        ra = job["require_animation"]
        if type(ra) is not bool:
            raise ValueError("glbcheck: require_animation must be a boolean")
    if type(job.get("require_skin", False)) is not bool:
        raise ValueError("glbcheck: require_skin must be a boolean")
    if "compare" in job or "stl_scale" in job:
        import model_exchange
        path = job.get("compare")
        if not isinstance(path, str) or not path.strip():
            raise ValueError("glbcheck: supply a compare path")
        model_exchange.validate_scale(job)
        if "stl_scale" in job and not path.startswith(("@", "$")) and not path.lower().endswith(".stl"):
            raise ValueError("stl_scale requires an STL comparison")


def _is_int(value) -> bool:
    return type(value) is int


def _element_byte_size(accessor_type: str, component_bytes: int) -> int:
    if accessor_type == "MAT2":
        return 2 * math.ceil(2 * component_bytes / 4) * 4
    if accessor_type == "MAT3":
        return 3 * math.ceil(3 * component_bytes / 4) * 4
    if accessor_type == "MAT4":
        return 4 * math.ceil(4 * component_bytes / 4) * 4
    return _ACCESSOR_TYPES[accessor_type] * component_bytes


def _decode_data_uri(uri: str, label: str) -> tuple[bytes, str | None]:
    if not uri.startswith("data:"):
        raise ValueError(f"{label} is not a data URI")
    header, sep, payload = uri[5:].partition(",")
    if not sep:
        raise ValueError(f"{label} has a malformed data URI (missing comma separator)")
    parts = [p for p in header.split(";") if p]
    is_base64 = bool(parts and parts[-1].lower() == "base64")
    if is_base64:
        parts = parts[:-1]
    mime = parts[0] if parts and "/" in parts[0] else None
    try:
        if is_base64:
            raw = base64.b64decode("".join(payload.split()), validate=True)
        else:
            raw = unquote_to_bytes(payload)
    except Exception as exc:
        raise ValueError(f"{label} has invalid embedded data URI payload: {exc}") from exc
    return raw, mime


def _parse_glb_container(path: Path) -> tuple[dict, bytes | None, dict]:
    raw = path.read_bytes()
    file_size = len(raw)
    if file_size < 20:
        raise ValueError(
            f"Invalid GLB 2.0 file ({file_size} bytes): file is truncated before the 20-byte header and first chunk."
        )
    magic, version, total_length = struct.unpack_from("<4sII", raw, 0)
    if magic != _GLB_MAGIC:
        raise ValueError(
            f"Invalid GLB magic {magic!r}: expected b'glTF'. Provide a binary glTF 2.0 (.glb) file."
        )
    if version != 2:
        raise ValueError(
            f"Unsupported GLB version {version}: only glTF 2.0 (version 2) is supported."
        )
    if total_length != file_size:
        raise ValueError(
            f"GLB header length mismatch: header declares {total_length} bytes, actual file size is {file_size} bytes."
        )
    if total_length % 4 != 0:
        raise ValueError(
            f"GLB total length {total_length} is not 4-byte aligned per glTF 2.0 specification."
        )

    offset = 12
    chunks = []
    json_bytes = None
    bin_bytes = None
    unknown_chunks = []

    while offset < total_length:
        if offset + 8 > total_length:
            raise ValueError(
                f"Truncated GLB chunk header at byte offset {offset}."
            )
        chunk_length, chunk_type = struct.unpack_from("<I4s", raw, offset)
        offset += 8
        if chunk_length % 4 != 0:
            raise ValueError(
                f"GLB chunk {chunk_type!r} has unaligned byte length {chunk_length} (must be a multiple of 4)."
            )
        if offset + chunk_length > total_length:
            raise ValueError(
                f"GLB chunk {chunk_type!r} extends past end of file ({offset + chunk_length} > {total_length})."
            )
        chunk_data = raw[offset : offset + chunk_length]
        offset += chunk_length
        chunk_idx = len(chunks)
        chunks.append(
            {
                "index": chunk_idx,
                "type": chunk_type.decode("ascii", errors="replace").rstrip("\x00"),
                "bytes": chunk_length,
            }
        )
        if chunk_idx == 0:
            if chunk_type != _CHUNK_JSON:
                raise ValueError(
                    f"First GLB chunk must be JSON, got {chunk_type!r}."
                )
            json_bytes = chunk_data
        elif chunk_type == _CHUNK_JSON:
            raise ValueError("Duplicate JSON chunk in GLB container.")
        elif chunk_type == _CHUNK_BIN:
            if chunk_idx != 1 or bin_bytes is not None:
                raise ValueError(
                    "GLB BIN chunk must appear at most once and immediately after the JSON chunk."
                )
            bin_bytes = chunk_data
        else:
            unknown_chunks.append(chunks[-1]["type"])

    if json_bytes is None:
        raise ValueError("GLB container is missing the required JSON chunk.")

    try:
        doc = json.loads(json_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"GLB JSON chunk is not valid UTF-8 JSON: {exc}") from exc

    if not isinstance(doc, dict):
        raise ValueError("GLB JSON root must be a JSON object.")

    container = {
        "glb_version": version,
        "file_bytes": file_size,
        "json_chunk_bytes": len(json_bytes),
        "bin_chunk_bytes": len(bin_bytes) if bin_bytes is not None else 0,
        "has_bin_chunk": bin_bytes is not None,
        "chunks": chunks,
        "unknown_chunks": unknown_chunks,
    }
    return doc, bin_bytes, container


def _node_local_matrix(node: dict, idx: int, errors: list[str]) -> np.ndarray:
    import numpy as np
    has_matrix = "matrix" in node
    has_trs = any(k in node for k in ("translation", "rotation", "scale"))
    if has_matrix and has_trs:
        errors.append(
            f"nodes[{idx}] defines both 'matrix' and TRS properties (disallowed by glTF 2.0)."
        )
    if has_matrix:
        m = node["matrix"]
        if not isinstance(m, list) or len(m) != 16 or not all(isinstance(v, (int, float)) and type(v) is not bool for v in m):
            errors.append(f"nodes[{idx}].matrix must be a 16-element numeric array.")
            return np.eye(4, dtype=np.float64)
        arr = np.array(m, dtype=np.float64)
        if not np.isfinite(arr).all():
            errors.append(f"nodes[{idx}].matrix contains non-finite values.")
            return np.eye(4, dtype=np.float64)
        return arr.reshape(4, 4).T

    t = node.get("translation", [0.0, 0.0, 0.0])
    r = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    s = node.get("scale", [1.0, 1.0, 1.0])
    for name, vals, expected in (("translation", t, 3), ("rotation", r, 4), ("scale", s, 3)):
        if (
            not isinstance(vals, list)
            or len(vals) != expected
            or not all(isinstance(v, (int, float)) and type(v) is not bool for v in vals)
        ):
            errors.append(f"nodes[{idx}].{name} must be a {expected}-element numeric array.")
            return np.eye(4, dtype=np.float64)
        if not np.isfinite(vals).all():
            errors.append(f"nodes[{idx}].{name} contains non-finite values.")
            return np.eye(4, dtype=np.float64)

    tx, ty, tz = map(float, t)
    qx, qy, qz, qw = map(float, r)
    sx, sy, sz = map(float, s)
    qnorm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if qnorm > 0:
        qx, qy, qz, qw = qx / qnorm, qy / qnorm, qz / qnorm, qw / qnorm
    else:
        qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0

    rot = np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw), 0.0],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw), 0.0],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy), 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    scale = np.diag([sx, sy, sz, 1.0])
    trans = np.eye(4, dtype=np.float64)
    trans[:3, 3] = [tx, ty, tz]
    return trans @ rot @ scale


def _read_accessor_array(
    accessor_idx: int,
    accessors: list[dict],
    buffer_views: list[dict],
    buffer_data: list[bytes | None],
) -> np.ndarray | None:
    import numpy as np
    acc = accessors[accessor_idx]
    bv_idx = acc.get("bufferView")
    if bv_idx is None:
        return None
    bv = buffer_views[bv_idx]
    buf = buffer_data[bv["buffer"]]
    if buf is None:
        return None
    _, dtype_str, comp_bytes = _COMPONENT_TYPES[acc["componentType"]]
    num_comp = _ACCESSOR_TYPES[acc["type"]]
    count = acc["count"]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride")
    if stride is None:
        stride = num_comp * comp_bytes
    if acc["type"] in ("MAT2", "MAT3", "MAT4"):
        return None
    shape = (count,) if num_comp == 1 else (count, num_comp)
    strides = (stride,) if num_comp == 1 else (stride, comp_bytes)
    return np.ndarray(shape=shape, dtype=dtype_str, buffer=buf, offset=offset, strides=strides)


def _triangle_indices(mode: int, raw_indices: np.ndarray) -> np.ndarray:
    import numpy as np
    idx = np.asarray(raw_indices, dtype=np.int64).reshape(-1)
    if mode == 4:
        usable = (len(idx) // 3) * 3
        return idx[:usable].reshape(-1, 3)
    if mode == 5:
        if len(idx) < 3:
            return np.empty((0, 3), dtype=np.int64)
        a = idx[:-2]
        b = idx[1:-1]
        c = idx[2:]
        tris = np.stack([a, b, c], axis=1)
        odd = np.arange(len(tris)) % 2 == 1
        tris[odd, 1], tris[odd, 2] = tris[odd, 2].copy(), tris[odd, 1].copy()
        return tris
    if mode == 6:
        if len(idx) < 3:
            return np.empty((0, 3), dtype=np.int64)
        first = np.full(len(idx) - 2, idx[0], dtype=np.int64)
        return np.stack([first, idx[1:-1], idx[2:]], axis=1)
    return np.empty((0, 3), dtype=np.int64)


def _skin_metrics(nodes, visible, skins, meshes, accessors, views, buffers, parents):
    """Strict check for raw, verifiable skin data after container and graph validation."""
    import numpy as np

    def ancestors(index):
        while index in parents:
            index = parents[index]
            yield index

    bound = set()
    max_error, peak, count = 0., 0, 0
    for index in visible:
        node = nodes[index]
        if "skin" not in node:
            continue
        if "mesh" not in node:
            raise ValueError(f"nodes[{index}] has a skin without a mesh")
        pair = node["skin"], node["mesh"]
        if pair in bound:
            continue
        bound.add(pair)
        skin = skins[node["skin"]]
        joints = set(skin["joints"])
        if len(joints) != len(skin["joints"]) or not joints <= visible:
            raise ValueError("Skin joints must be unique nodes in the active scene")
        roots = {j for j in joints if joints.isdisjoint(ancestors(j))}
        # Control bones of a Blender rig often stand beside the body's own tree. One node above both is enough.
        shared = set.intersection(*({j, *ancestors(j)} for j in roots))
        if not shared:
            raise ValueError("The joints of a skin need one common node above them")
        if "skeleton" in skin and skin["skeleton"] not in shared:
            raise ValueError("Skin skeleton must be an ancestor of all joints")
        for prim in meshes[node["mesh"]]["primitives"]:
            attrs = prim["attributes"]
            n = accessors[attrs["POSITION"]]["count"]
            weights = np.zeros(n)
            influences = np.zeros(n, dtype=int)
            keys = {k for k in attrs if k.startswith(("JOINTS_", "WEIGHTS_"))}
            if not keys or keys != {f"{tag}_{i}" for tag in ("JOINTS", "WEIGHTS")
                                    for i in range(len(keys) // 2)}:
                raise ValueError("Expected paired JOINTS_0 / WEIGHTS_0 and consecutive sets")
            if "KHR_draco_mesh_compression" in prim.get("extensions", {}):
                raise ValueError("Decompress the skin before checking weights")
            for key in sorted(keys):
                acc = accessors[attrs[key]]
                kind = acc["componentType"]
                is_joint = key.startswith("JOINTS")
                integer = kind in (5121, 5123)
                if (acc["type"] != "VEC4" or acc["count"] != n or "sparse" in acc
                        or not (integer or (not is_joint and kind == 5126))
                        or acc.get("normalized", False) != (integer and not is_joint)):
                    raise ValueError(f"Invalid {key} accessor, expected dense VEC4 per vertex")
                data = _read_accessor_array(attrs[key], accessors, views, buffers)
                if data is None:
                    raise ValueError(f"Cannot verify {key} without raw buffer data")
                if is_joint:
                    if np.any(data >= len(joints)):
                        raise ValueError(f"{key} index exceeds skin joint count")
                    continue
                if integer:
                    data = data / np.iinfo(data.dtype).max
                if not np.isfinite(data).all() or (data < 0).any() or (data > 1).any():
                    raise ValueError(f"{key} must be finite and in [0,1]")
                weights += data.sum(axis=1, dtype=float)
                influences += np.count_nonzero(data, axis=1)
            max_error = max(max_error, float(np.abs(weights - 1).max()))
            peak = max(peak, int(influences.max()))
            count += n
    if not count:
        raise ValueError("Expected a mesh with a skin in the active scene")
    if max_error > 1e-4:
        raise ValueError(f"Skin weights must sum to 1 per vertex (max error {max_error:.6g})")
    return {"vertices": count, "max_influences": peak, "max_weight_error": max_error}


def _inspect(
    path: str | Path,
    max_triangles: int | None = None,
    require_animation: bool = False,
    require_skin: bool = False,
    *, allow_open: bool = False, check_quality: bool = True, deep: bool = False,
) -> tuple[dict, list[str]]:
    import numpy as np
    from PIL import Image
    from mesh_quality import quality_codes, topology_summary
    if type(allow_open) is not bool:
        raise ValueError("allow_open must be a boolean")
    if max_triangles is not None and (type(max_triangles) is not int or max_triangles <= 0):
        raise ValueError("max_triangles must be a positive integer")
    if type(require_animation) is not bool:
        raise ValueError("require_animation must be a boolean")
    if type(require_skin) is not bool:
        raise ValueError("require_skin must be a boolean")

    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"GLB file not found: {file_path}")
    if not file_path.is_file():
        raise ValueError(f"GLB input must be a file, not a directory: {file_path}")

    doc, bin_bytes, container = _parse_glb_container(file_path)

    errors: list[str] = []
    warnings: list[str] = []
    limitations: list[str] = [
        "Static GLB 2.0 inspection only: visual quality, shading, UV distortion, silhouette, and Blender/engine import fidelity are not verified.",
        "Physics collision hulls, in-motion foot contact, and animation loop continuity require Blender or target-engine review.",
    ]

    if container["unknown_chunks"]:
        warnings.append(
            f"GLB contains non-standard chunk types: {container['unknown_chunks']}."
        )

    # Asset metadata
    asset = doc.get("asset")
    if not isinstance(asset, dict):
        errors.append("Missing required 'asset' object in glTF JSON.")
        asset = {}
    asset_version = asset.get("version")
    if not isinstance(asset_version, str) or not asset_version.startswith("2."):
        errors.append(
            f"Unsupported glTF asset.version {asset_version!r}: expected '2.0'."
        )
    min_version = asset.get("minVersion")
    if min_version is not None:
        if not isinstance(min_version, str) or not min_version.startswith("2."):
            errors.append(f"Unsupported glTF asset.minVersion {min_version!r}.")
        elif min_version != "2.0":
            warnings.append(f"glTF asset declares minVersion={min_version!r}.")

    # Extensions
    ext_used = doc.get("extensionsUsed", [])
    ext_required = doc.get("extensionsRequired", [])
    if not isinstance(ext_used, list) or not all(isinstance(x, str) for x in ext_used):
        errors.append("extensionsUsed must be a list of strings.")
        ext_used = []
    if not isinstance(ext_required, list) or not all(isinstance(x, str) for x in ext_required):
        errors.append("extensionsRequired must be a list of strings.")
        ext_required = []
    if ext_used:
        limitations.append(
            f"glTF extensions listed ({', '.join(ext_used)}) are inspected structurally but not semantically executed."
        )

    # Top-level arrays type check
    array_sections = (
        "buffers",
        "bufferViews",
        "accessors",
        "meshes",
        "nodes",
        "scenes",
        "materials",
        "textures",
        "images",
        "samplers",
        "skins",
        "animations",
        "cameras",
    )
    sections: dict[str, list] = {}
    for key in array_sections:
        val = doc.get(key, [])
        if not isinstance(val, list):
            errors.append(f"Top-level '{key}' must be a JSON array.")
            sections[key] = []
        else:
            sections[key] = val

    buffers = sections["buffers"]
    buffer_views = sections["bufferViews"]
    accessors = sections["accessors"]
    meshes = sections["meshes"]
    nodes = sections["nodes"]
    scenes = sections["scenes"]
    materials = sections["materials"]
    textures = sections["textures"]
    images = sections["images"]
    samplers = sections["samplers"]
    skins = sections["skins"]
    animations = sections["animations"]
    cameras = sections["cameras"]

    # 1. Buffers & self-containment
    buffer_data: list[bytes | None] = []
    buffer_byte_lengths: list[int] = []
    external_buffers: list[dict] = []
    data_uri_buffers = 0
    for i, buf in enumerate(buffers):
        if not isinstance(buf, dict):
            errors.append(f"buffers[{i}] must be a JSON object.")
            buffer_data.append(None)
            buffer_byte_lengths.append(0)
            continue
        blen = buf.get("byteLength")
        if not _is_int(blen) or blen < 0:
            errors.append(f"buffers[{i}].byteLength must be a non-negative integer.")
            blen = 0
        buffer_byte_lengths.append(blen)
        if "uri" in buf:
            uri = buf["uri"]
            if not isinstance(uri, str) or not uri:
                errors.append(f"buffers[{i}].uri must be a non-empty string.")
                buffer_data.append(None)
            elif not uri.startswith("data:"):
                external_buffers.append({"index": i, "uri": uri})
                errors.append(
                    f"External buffer URI at buffers[{i}] ({uri!r}): re-export as a self-contained GLB with embedded binary buffers."
                )
                buffer_data.append(None)
            else:
                data_uri_buffers += 1
                try:
                    decoded, _ = _decode_data_uri(uri, f"buffers[{i}]")
                    if len(decoded) < blen:
                        errors.append(
                            f"buffers[{i}] data URI decoded to {len(decoded)} bytes, smaller than byteLength={blen}."
                        )
                        buffer_data.append(None)
                    else:
                        buffer_data.append(decoded[:blen])
                except ValueError as exc:
                    errors.append(str(exc))
                    buffer_data.append(None)
        else:
            ext = buf.get("extensions") if isinstance(buf.get("extensions"), dict) else {}
            if i != 0 and "EXT_meshopt_compression" in ext:
                buffer_data.append(None)
                limitations.append(
                    f"buffers[{i}] is an EXT_meshopt_compression fallback buffer; compressed bufferViews were not decoded."
                )
            elif i != 0:
                errors.append(
                    f"buffers[{i}] omits 'uri' (only buffers[0] may reference the GLB BIN chunk)."
                )
                buffer_data.append(None)
            elif bin_bytes is None:
                errors.append(
                    f"buffers[0] references the GLB BIN chunk (byteLength={blen}), but the GLB has no BIN chunk."
                )
                buffer_data.append(None)
            elif len(bin_bytes) < blen:
                errors.append(
                    f"GLB BIN chunk is {len(bin_bytes)} bytes, smaller than buffers[0].byteLength={blen}."
                )
                buffer_data.append(None)
            else:
                buffer_data.append(bin_bytes[:blen])

    # 2. BufferViews validation
    valid_bv = [False] * len(buffer_views)
    for i, bv in enumerate(buffer_views):
        if not isinstance(bv, dict):
            errors.append(f"bufferViews[{i}] must be a JSON object.")
            continue
        b_idx = bv.get("buffer")
        b_off = bv.get("byteOffset", 0)
        b_len = bv.get("byteLength")
        stride = bv.get("byteStride")
        ok = True
        if not _is_int(b_idx) or not (0 <= b_idx < len(buffers)):
            errors.append(f"bufferViews[{i}].buffer index {b_idx!r} is out of range.")
            ok = False
        if not _is_int(b_off) or b_off < 0:
            errors.append(f"bufferViews[{i}].byteOffset must be a non-negative integer.")
            ok = False
        if not _is_int(b_len) or b_len <= 0:
            errors.append(f"bufferViews[{i}].byteLength must be a positive integer.")
            ok = False
        if stride is not None and (not _is_int(stride) or not (4 <= stride <= 252) or stride % 4 != 0):
            errors.append(
                f"bufferViews[{i}].byteStride={stride!r} must be a multiple of 4 in [4, 252]."
            )
            ok = False
        if ok and b_off + b_len > buffer_byte_lengths[b_idx]:
            errors.append(
                f"bufferViews[{i}] range [{b_off}, {b_off + b_len}) exceeds buffers[{b_idx}].byteLength ({buffer_byte_lengths[b_idx]})."
            )
            ok = False
        valid_bv[i] = ok

    # 3. Accessors validation
    valid_acc = [False] * len(accessors)
    sparse_accessors = 0
    for i, acc in enumerate(accessors):
        if not isinstance(acc, dict):
            errors.append(f"accessors[{i}] must be a JSON object.")
            continue
        ctype = acc.get("componentType")
        atype = acc.get("type")
        count = acc.get("count")
        ok = True
        if ctype not in _COMPONENT_TYPES:
            errors.append(f"accessors[{i}].componentType {ctype!r} is invalid.")
            ok = False
        if atype not in _ACCESSOR_TYPES:
            errors.append(f"accessors[{i}].type {atype!r} is invalid.")
            ok = False
        if not _is_int(count) or count <= 0:
            errors.append(f"accessors[{i}].count must be a positive integer.")
            ok = False

        if "bufferView" in acc:
            bv_idx = acc["bufferView"]
            a_off = acc.get("byteOffset", 0)
            if not _is_int(bv_idx) or not (0 <= bv_idx < len(buffer_views)):
                errors.append(f"accessors[{i}].bufferView index {bv_idx!r} is out of range.")
                ok = False
            elif not valid_bv[bv_idx]:
                ok = False
            elif not _is_int(a_off) or a_off < 0:
                errors.append(f"accessors[{i}].byteOffset must be a non-negative integer.")
                ok = False
            elif ok:
                bv = buffer_views[bv_idx]
                _, _, comp_bytes = _COMPONENT_TYPES[ctype]
                elem_size = _element_byte_size(atype, comp_bytes)
                stride = bv.get("byteStride")
                if stride is not None:
                    if stride < elem_size:
                        errors.append(
                            f"accessors[{i}] element size {elem_size} exceeds bufferViews[{bv_idx}].byteStride {stride}."
                        )
                        ok = False
                    span = a_off + (count - 1) * stride + elem_size
                else:
                    span = a_off + count * elem_size
                if span > bv["byteLength"]:
                    errors.append(
                        f"accessors[{i}] byte span ({span}) exceeds bufferViews[{bv_idx}].byteLength ({bv['byteLength']})."
                    )
                    ok = False

        if "sparse" in acc:
            sparse_accessors += 1
            sp = acc["sparse"]
            if not isinstance(sp, dict):
                errors.append(f"accessors[{i}].sparse must be an object.")
                ok = False
            else:
                scount = sp.get("count")
                if not _is_int(scount) or scount <= 0 or (ok and scount > count):
                    errors.append(f"accessors[{i}].sparse.count is invalid.")
                    ok = False
                for part in ("indices", "values"):
                    sub = sp.get(part)
                    if not isinstance(sub, dict):
                        errors.append(f"accessors[{i}].sparse.{part} must be an object.")
                        ok = False
                        continue
                    sbv = sub.get("bufferView")
                    if not _is_int(sbv) or not (0 <= sbv < len(buffer_views)) or not valid_bv[sbv]:
                        errors.append(f"accessors[{i}].sparse.{part}.bufferView is invalid.")
                        ok = False
        valid_acc[i] = ok

    # 4. Images & Textures self-containment and inspection
    external_images: list[dict] = []
    image_reports: list[dict] = []
    total_image_bytes = 0
    ktx2_seen = False
    for i, img in enumerate(images):
        if not isinstance(img, dict):
            errors.append(f"images[{i}] must be a JSON object.")
            continue
        has_uri = "uri" in img
        has_bv = "bufferView" in img
        if not has_uri and not has_bv:
            errors.append(
                f"images[{i}] has neither 'bufferView' nor 'uri'; pack image data into the GLB."
            )
            continue
        img_bytes: bytes | None = None
        mime = img.get("mimeType")
        source_kind = "bufferView"
        if has_uri:
            source_kind = "data_uri"
            uri = img["uri"]
            if not isinstance(uri, str) or not uri:
                errors.append(f"images[{i}].uri must be a non-empty string.")
                continue
            if not uri.startswith("data:"):
                external_images.append({"index": i, "uri": uri})
                errors.append(
                    f"External image URI at images[{i}] ({uri!r}): pack textures and re-export as a self-contained GLB."
                )
                continue
            try:
                img_bytes, uri_mime = _decode_data_uri(uri, f"images[{i}]")
                mime = mime or uri_mime
            except ValueError as exc:
                errors.append(str(exc))
                continue
        else:
            bv_idx = img["bufferView"]
            if not mime or not isinstance(mime, str):
                errors.append(
                    f"images[{i}] uses bufferView without required 'mimeType'."
                )
            if not _is_int(bv_idx) or not (0 <= bv_idx < len(buffer_views)) or not valid_bv[bv_idx]:
                errors.append(f"images[{i}].bufferView index {bv_idx!r} is invalid.")
                continue
            bv = buffer_views[bv_idx]
            buf = buffer_data[bv["buffer"]]
            if buf is not None:
                b_off = bv.get("byteOffset", 0)
                img_bytes = buf[b_off : b_off + bv["byteLength"]]

        entry: dict = {
            "index": i,
            "name": img.get("name"),
            "source": source_kind,
            "mime_type": mime,
            "bytes": len(img_bytes) if img_bytes is not None else 0,
            "size": None,
            "has_alpha": None,
        }
        if img_bytes is not None:
            total_image_bytes += len(img_bytes)
            if mime in ("image/ktx2", "image/vnd-ms.dds"):
                ktx2_seen = True
            else:
                try:
                    with Image.open(io.BytesIO(img_bytes)) as im:
                        entry["size"] = [im.width, im.height]
                        entry["format"] = im.format
                        entry["mode"] = im.mode
                        entry["has_alpha"] = "A" in im.getbands()
                        if max(im.width, im.height) > 2048:
                            warnings.append(
                                f"images[{i}] ({im.width}x{im.height}) exceeds 2048px; inspect VRAM budget."
                            )
                except Exception as exc:
                    errors.append(f"images[{i}] embedded bytes could not be decoded as an image: {exc}")
        image_reports.append(entry)

    if ktx2_seen:
        limitations.append(
            "Embedded KTX2/compressed textures were not decoded by Pillow; dimensions and alpha were not inspected."
        )

    for i, tex in enumerate(textures):
        if not isinstance(tex, dict):
            errors.append(f"textures[{i}] must be a JSON object.")
            continue
        if "source" in tex:
            src = tex["source"]
            if not _is_int(src) or not (0 <= src < len(images)):
                errors.append(f"textures[{i}].source index {src!r} is out of range.")
        if "sampler" in tex:
            smp = tex["sampler"]
            if not _is_int(smp) or not (0 <= smp < len(samplers)):
                errors.append(f"textures[{i}].sampler index {smp!r} is out of range.")

    # 5. Materials summary
    material_names = []
    alpha_modes: dict[str, int] = {}
    double_sided_count = 0
    unlit_count = 0
    materials_using_textures = set()
    for i, mat in enumerate(materials):
        if not isinstance(mat, dict):
            errors.append(f"materials[{i}] must be a JSON object.")
            continue
        material_names.append(mat.get("name") or f"material_{i}")
        am = mat.get("alphaMode", "OPAQUE")
        alpha_modes[am] = alpha_modes.get(am, 0) + 1
        if mat.get("doubleSided"):
            double_sided_count += 1
        if isinstance(mat.get("extensions"), dict) and "KHR_materials_unlit" in mat["extensions"]:
            unlit_count += 1
        pbr = mat.get("pbrMetallicRoughness") or {}
        if any(k in pbr for k in ("baseColorTexture", "metallicRoughnessTexture")) or any(
            k in mat for k in ("normalTexture", "occlusionTexture", "emissiveTexture")
        ):
            materials_using_textures.add(i)

    # 6. Meshes & primitives inspection
    mesh_triangles: list[int] = []
    mesh_local_positions: list[list[np.ndarray]] = []
    mesh_fallback_bounds: list[tuple[np.ndarray, np.ndarray] | None] = []
    mesh_morph_counts: list[int] = []

    total_vertices = 0
    total_triangles = 0
    total_primitives = 0
    non_triangle_primitives = 0
    skinned_primitives = 0
    morph_target_primitives = 0
    attributes_union: set[str] = set()
    missing_normals = 0
    missing_uvs_for_textured = 0
    uv_triangles = 0
    compressed_primitives = 0
    sparse_position_primitives = 0

    totals = dict(components=0, open_edges=0, nonmanifold_edges=0,
                  degenerate_triangles=0, duplicate_triangles=0, winding_conflicts=0)
    codes = set()
    topo_checked_primitives = 0
    max_edge_incidence = 0

    mesh_quantized = "KHR_mesh_quantization" in ext_used
    meshopt_compressed = "EXT_meshopt_compression" in ext_used

    for m_idx, mesh in enumerate(meshes):
        if not isinstance(mesh, dict) or not isinstance(mesh.get("primitives"), list) or not mesh["primitives"]:
            errors.append(f"meshes[{m_idx}] must define a non-empty 'primitives' array.")
            mesh_triangles.append(0)
            mesh_local_positions.append([])
            mesh_fallback_bounds.append(None)
            mesh_morph_counts.append(0)
            continue

        m_tris = 0
        m_pos_arrays: list[np.ndarray] = []
        m_min: np.ndarray | None = None
        m_max: np.ndarray | None = None
        m_morph_count = 0
        parts = []

        for p_idx, prim in enumerate(mesh["primitives"]):
            total_primitives += 1
            if not isinstance(prim, dict):
                errors.append(f"meshes[{m_idx}].primitives[{p_idx}] must be an object.")
                continue
            mode = prim.get("mode", 4)
            if mode not in _PRIMITIVE_MODES:
                errors.append(f"meshes[{m_idx}].primitives[{p_idx}].mode {mode!r} is invalid.")
                continue
            attrs = prim.get("attributes")
            if not isinstance(attrs, dict) or "POSITION" not in attrs:
                errors.append(
                    f"meshes[{m_idx}].primitives[{p_idx}] is missing required POSITION attribute."
                )
                continue

            attributes_union.update(attrs.keys())
            if "NORMAL" not in attrs:
                missing_normals += 1
            if "JOINTS_0" in attrs and "WEIGHTS_0" in attrs:
                skinned_primitives += 1

            targets = prim.get("targets", [])
            if isinstance(targets, list) and targets:
                morph_target_primitives += 1
                m_morph_count = max(m_morph_count, len(targets))

            mat_idx = prim.get("material")
            if mat_idx is not None:
                if not _is_int(mat_idx) or not (0 <= mat_idx < len(materials)):
                    errors.append(
                        f"meshes[{m_idx}].primitives[{p_idx}].material index {mat_idx!r} is out of range."
                    )
                elif mat_idx in materials_using_textures and "TEXCOORD_0" not in attrs:
                    missing_uvs_for_textured += 1

            attrs_valid = True
            for attr_name, acc_idx in attrs.items():
                if not _is_int(acc_idx) or not (0 <= acc_idx < len(accessors)) or not valid_acc[acc_idx]:
                    errors.append(
                        f"meshes[{m_idx}].primitives[{p_idx}].attributes.{attr_name} references invalid accessor {acc_idx!r}."
                    )
                    attrs_valid = False
            if not attrs_valid:
                continue

            pos_acc_idx = attrs["POSITION"]
            pos_acc = accessors[pos_acc_idx]
            if pos_acc["type"] != "VEC3":
                errors.append(
                    f"meshes[{m_idx}].primitives[{p_idx}] POSITION accessor must be VEC3, got {pos_acc['type']}."
                )
                continue
            if pos_acc["componentType"] != 5126 and not mesh_quantized:
                errors.append(
                    f"meshes[{m_idx}].primitives[{p_idx}] POSITION componentType must be FLOAT (5126) without KHR_mesh_quantization."
                )

            v_count = pos_acc["count"]
            total_vertices += v_count

            idx_acc_idx = prim.get("indices")
            if idx_acc_idx is not None:
                if not _is_int(idx_acc_idx) or not (0 <= idx_acc_idx < len(accessors)) or not valid_acc[idx_acc_idx]:
                    errors.append(
                        f"meshes[{m_idx}].primitives[{p_idx}].indices references invalid accessor {idx_acc_idx!r}."
                    )
                    continue
                idx_acc = accessors[idx_acc_idx]
                if idx_acc["type"] != "SCALAR" or idx_acc["componentType"] not in _INDEX_COMPONENT_TYPES:
                    errors.append(
                        f"meshes[{m_idx}].primitives[{p_idx}].indices must be an unsigned integer SCALAR accessor."
                    )
                    continue
                elem_count = idx_acc["count"]
            else:
                elem_count = v_count

            if mode == 4:
                if elem_count % 3 != 0:
                    errors.append(
                        f"meshes[{m_idx}].primitives[{p_idx}] TRIANGLES count {elem_count} is not divisible by 3."
                    )
                p_tris = elem_count // 3
            elif mode in (5, 6):
                p_tris = max(0, elem_count - 2)
            else:
                p_tris = 0
                non_triangle_primitives += 1

            m_tris += p_tris
            total_triangles += p_tris
            if "TEXCOORD_0" in attrs:
                uv_triangles += p_tris

            prim_exts = prim.get("extensions") if isinstance(prim.get("extensions"), dict) else {}
            is_compressed = (
                "KHR_draco_mesh_compression" in prim_exts
                or (
                    meshopt_compressed
                    and "bufferView" in pos_acc
                    and isinstance(buffer_views[pos_acc["bufferView"]].get("extensions"), dict)
                    and "EXT_meshopt_compression" in buffer_views[pos_acc["bufferView"]]["extensions"]
                )
            )
            if is_compressed:
                compressed_primitives += 1
                if isinstance(pos_acc.get("min"), list) and len(pos_acc["min"]) == 3 and isinstance(pos_acc.get("max"), list) and len(pos_acc["max"]) == 3:
                    pmin = np.array(pos_acc["min"], dtype=np.float64)
                    pmax = np.array(pos_acc["max"], dtype=np.float64)
                    if np.isfinite(pmin).all() and np.isfinite(pmax).all():
                        m_min = pmin if m_min is None else np.minimum(m_min, pmin)
                        m_max = pmax if m_max is None else np.maximum(m_max, pmax)
                continue

            if "sparse" in pos_acc:
                sparse_position_primitives += 1

            pos_arr = _read_accessor_array(pos_acc_idx, accessors, buffer_views, buffer_data)
            if pos_arr is None:
                if isinstance(pos_acc.get("min"), list) and len(pos_acc["min"]) == 3 and isinstance(pos_acc.get("max"), list) and len(pos_acc["max"]) == 3:
                    pmin = np.array(pos_acc["min"], dtype=np.float64)
                    pmax = np.array(pos_acc["max"], dtype=np.float64)
                    if np.isfinite(pmin).all() and np.isfinite(pmax).all():
                        m_min = pmin if m_min is None else np.minimum(m_min, pmin)
                        m_max = pmax if m_max is None else np.maximum(m_max, pmax)
                continue

            if not np.isfinite(pos_arr).all():
                errors.append(
                    f"meshes[{m_idx}].primitives[{p_idx}] contains NaN or Inf vertex coordinates."
                )
                continue

            pmin = pos_arr.min(axis=0).astype(np.float64)
            pmax = pos_arr.max(axis=0).astype(np.float64)
            m_min = pmin if m_min is None else np.minimum(m_min, pmin)
            m_max = pmax if m_max is None else np.maximum(m_max, pmax)
            if len(pos_arr) <= _EXACT_WORLD_VERT_LIMIT:
                m_pos_arrays.append(pos_arr.astype(np.float64, copy=False))
            else:
                corners = np.array(
                    [
                        [x, y, z]
                        for x in (pmin[0], pmax[0])
                        for y in (pmin[1], pmax[1])
                        for z in (pmin[2], pmax[2])
                    ],
                    dtype=np.float64,
                )
                m_pos_arrays.append(corners)

            if mode in (4, 5, 6) and p_tris > 0:
                if idx_acc_idx is not None:
                    raw_idx = _read_accessor_array(idx_acc_idx, accessors, buffer_views, buffer_data)
                    if raw_idx is None:
                        continue
                    if len(raw_idx) > 0 and int(raw_idx.max()) >= v_count:
                        errors.append(
                            f"meshes[{m_idx}].primitives[{p_idx}] index {int(raw_idx.max())} out of range for {v_count} vertices."
                        )
                        continue
                    faces = _triangle_indices(mode, raw_idx)
                else:
                    faces = _triangle_indices(mode, np.arange(v_count, dtype=np.int64))

                parts.append((pos_arr, faces))

        # Material boundaries split a single surface into primitives. Weld
        # across these splits, but never across different meshes or instances.
        if parts:
            pos, faces = parts[0]
            if len(parts) > 1:
                starts = np.cumsum([0] + [len(p) for p, _ in parts[:-1]])
                pos = np.concatenate([p for p, _ in parts])
                faces = np.concatenate([f + offset for (_, f), offset in zip(parts, starts)])
            topo = topology_summary(pos, faces)
            max_edge_incidence = max(max_edge_incidence, topo["max_edge_incidence"])
            topo_checked_primitives += len(parts)
            for key in totals:
                totals[key] += topo[key]
            codes.update(quality_codes(topo, len(faces), allow_open))
        mesh_triangles.append(m_tris)
        mesh_local_positions.append(m_pos_arrays)
        mesh_fallback_bounds.append((m_min, m_max) if m_min is not None and m_max is not None else None)
        mesh_morph_counts.append(m_morph_count)

    if compressed_primitives:
        limitations.append(
            f"{compressed_primitives} primitive(s) use compressed buffers (Draco/meshopt); raw vertex NaN, index bounds, and edge topology checks were skipped for those primitives."
        )
    if sparse_position_primitives:
        limitations.append(
            f"{sparse_position_primitives} primitive(s) use sparse POSITION accessors; sparse overrides were not applied during bounds/topology analysis."
        )
    if not meshes or total_triangles == 0:
        errors.append(
            "GLB contains no triangle geometry (0 triangles); inspect export settings or source mesh."
        )

    # 7. Nodes, scene graph, instanced triangles & world-space bounds
    parent_map: dict[int, int] = {}
    node_matrices: list[np.ndarray] = []
    for i, node in enumerate(nodes):
        if not isinstance(node, dict):
            errors.append(f"nodes[{i}] must be a JSON object.")
            node_matrices.append(np.eye(4, dtype=np.float64))
            continue
        node_matrices.append(_node_local_matrix(node, i, errors))
        if "mesh" in node:
            m_idx = node["mesh"]
            if not _is_int(m_idx) or not (0 <= m_idx < len(meshes)):
                errors.append(f"nodes[{i}].mesh index {m_idx!r} is out of range.")
        if "skin" in node:
            s_idx = node["skin"]
            if not _is_int(s_idx) or not (0 <= s_idx < len(skins)):
                errors.append(f"nodes[{i}].skin index {s_idx!r} is out of range.")
        if "camera" in node:
            c_idx = node["camera"]
            if not _is_int(c_idx) or not (0 <= c_idx < len(cameras)):
                errors.append(f"nodes[{i}].camera index {c_idx!r} is out of range.")
        children = node.get("children", [])
        if not isinstance(children, list):
            errors.append(f"nodes[{i}].children must be a list.")
        else:
            for c in children:
                if not _is_int(c) or not (0 <= c < len(nodes)):
                    errors.append(f"nodes[{i}].children contains out-of-range node index {c!r}.")
                elif c in parent_map:
                    errors.append(f"nodes[{c}] has multiple parents ({parent_map[c]} and {i}); glTF hierarchy must be a tree.")
                else:
                    parent_map[c] = i

    default_scene_idx = doc.get("scene")
    scene_roots: list[int] = []
    if scenes:
        if default_scene_idx is None:
            default_scene_idx = 0
        if not _is_int(default_scene_idx) or not (0 <= default_scene_idx < len(scenes)):
            errors.append(f"Default scene index {default_scene_idx!r} is out of range.")
        else:
            sc = scenes[default_scene_idx]
            if not isinstance(sc, dict):
                errors.append(f"scenes[{default_scene_idx}] must be a JSON object.")
            else:
                rnodes = sc.get("nodes", [])
                if not isinstance(rnodes, list):
                    errors.append(f"scenes[{default_scene_idx}].nodes must be a list.")
                else:
                    for r in rnodes:
                        if not _is_int(r) or not (0 <= r < len(nodes)):
                            errors.append(
                                f"scenes[{default_scene_idx}].nodes contains out-of-range index {r!r}."
                            )
                        else:
                            scene_roots.append(r)
    else:
        scene_roots = [i for i in range(len(nodes)) if i not in parent_map]

    instanced_triangles = draw_calls = 0
    mesh_node_count = 0
    world_min: np.ndarray | None = None
    world_max: np.ndarray | None = None
    visited_in_walk: set[int] = set()

    def walk(node_idx: int, parent_world: np.ndarray, stack: set[int]) -> None:
        nonlocal instanced_triangles, draw_calls, mesh_node_count, world_min, world_max
        if node_idx in stack:
            errors.append(f"Cycle detected in node hierarchy at nodes[{node_idx}].")
            return
        if node_idx in visited_in_walk:
            return
        visited_in_walk.add(node_idx)
        stack.add(node_idx)
        world = parent_world @ node_matrices[node_idx]
        node = nodes[node_idx]
        if isinstance(node, dict):
            m_idx = node.get("mesh")
            if _is_int(m_idx) and 0 <= m_idx < len(meshes):
                mesh_node_count += 1
                instanced_triangles += mesh_triangles[m_idx]
                mesh = meshes[m_idx]
                if isinstance(mesh, dict) and isinstance(mesh.get("primitives"), list):
                    draw_calls += len(mesh["primitives"])
                rot_scale = world[:3, :3].T
                trans = world[:3, 3]
                if mesh_local_positions[m_idx]:
                    for pts in mesh_local_positions[m_idx]:
                        wpts = pts @ rot_scale + trans
                        pmin = wpts.min(axis=0)
                        pmax = wpts.max(axis=0)
                        world_min = pmin if world_min is None else np.minimum(world_min, pmin)
                        world_max = pmax if world_max is None else np.maximum(world_max, pmax)
                elif mesh_fallback_bounds[m_idx] is not None:
                    bmin, bmax = mesh_fallback_bounds[m_idx]
                    corners = np.array(
                        [
                            [x, y, z]
                            for x in (bmin[0], bmax[0])
                            for y in (bmin[1], bmax[1])
                            for z in (bmin[2], bmax[2])
                        ],
                        dtype=np.float64,
                    )
                    wpts = corners @ rot_scale + trans
                    pmin = wpts.min(axis=0)
                    pmax = wpts.max(axis=0)
                    world_min = pmin if world_min is None else np.minimum(world_min, pmin)
                    world_max = pmax if world_max is None else np.maximum(world_max, pmax)
            for child in node.get("children", []) if isinstance(node.get("children"), list) else []:
                if _is_int(child) and 0 <= child < len(nodes):
                    walk(child, world, stack)
        stack.remove(node_idx)

    identity = np.eye(4, dtype=np.float64)
    for root in scene_roots:
        walk(root, identity, set())

    # Detect cycles in disconnected node subgraphs not reachable from scene_roots
    for n_idx in range(len(nodes)):
        if n_idx not in visited_in_walk:
            cur = n_idx
            seen = set()
            while cur in parent_map:
                if cur in seen:
                    errors.append(f"Cycle detected in disconnected node hierarchy at nodes[{cur}].")
                    break
                seen.add(cur)
                cur = parent_map[cur]

    # Fallback bounds if meshes exist without scene nodes
    if world_min is None:
        for b in mesh_fallback_bounds:
            if b is not None:
                world_min = b[0] if world_min is None else np.minimum(world_min, b[0])
                world_max = b[1] if world_max is None else np.maximum(world_max, b[1])

    bounds_report = None
    if world_min is not None and world_max is not None:
        size = world_max - world_min
        bounds_report = {
            "min": [round(float(x), 6) for x in world_min],
            "max": [round(float(x), 6) for x in world_max],
            "size": [round(float(x), 6) for x in size],
        }

    # 8. Skins & Animations (Action Readiness)
    skin_joint_nodes: set[int] = set()
    total_joints = 0
    for s_idx, skin in enumerate(skins):
        if not isinstance(skin, dict):
            errors.append(f"skins[{s_idx}] must be a JSON object.")
            continue
        joints = skin.get("joints")
        if not isinstance(joints, list) or not joints:
            errors.append(f"skins[{s_idx}].joints must be a non-empty list of node indices.")
            continue
        total_joints += len(joints)
        for j in joints:
            if not _is_int(j) or not (0 <= j < len(nodes)):
                errors.append(f"skins[{s_idx}].joints contains out-of-range node index {j!r}.")
            else:
                skin_joint_nodes.add(j)
        if "skeleton" in skin:
            sk = skin["skeleton"]
            if not _is_int(sk) or not (0 <= sk < len(nodes)):
                errors.append(f"skins[{s_idx}].skeleton index {sk!r} is out of range.")
        if "inverseBindMatrices" in skin:
            ibm = skin["inverseBindMatrices"]
            if not _is_int(ibm) or not (0 <= ibm < len(accessors)) or not valid_acc[ibm]:
                errors.append(f"skins[{s_idx}].inverseBindMatrices accessor {ibm!r} is invalid.")
            else:
                ibm_acc = accessors[ibm]
                if ibm_acc["type"] != "MAT4" or ibm_acc["componentType"] != 5126 or ibm_acc["count"] < len(joints):
                    errors.append(
                        f"skins[{s_idx}].inverseBindMatrices must be FLOAT MAT4 with count >= {len(joints)}."
                    )

    anim_reports = []
    valid_anim_count = 0
    anim_warnings: list[str] = []
    total_animated_channels = 0
    any_anim_structural_error = False

    for a_idx, anim in enumerate(animations):
        if not isinstance(anim, dict):
            errors.append(f"animations[{a_idx}] must be a JSON object.")
            any_anim_structural_error = True
            continue
        aname = anim.get("name") or f"animation_{a_idx}"
        channels = anim.get("channels", [])
        samplers_a = anim.get("samplers", [])
        issues: list[str] = []
        if not isinstance(channels, list) or not isinstance(samplers_a, list):
            errors.append(f"animations[{a_idx}] ('{aname}') must define 'channels' and 'samplers' arrays.")
            any_anim_structural_error = True
            continue

        sampler_meta: list[dict | None] = []
        for s_idx, smp in enumerate(samplers_a):
            if not isinstance(smp, dict):
                msg = f"animations[{a_idx}].samplers[{s_idx}] must be an object."
                errors.append(msg)
                issues.append(msg)
                sampler_meta.append(None)
                any_anim_structural_error = True
                continue
            in_idx = smp.get("input")
            out_idx = smp.get("output")
            interp = smp.get("interpolation", "LINEAR")
            s_ok = True
            if interp not in _ANIM_INTERPOLATIONS:
                msg = f"animations[{a_idx}].samplers[{s_idx}].interpolation {interp!r} is invalid."
                errors.append(msg)
                issues.append(msg)
                s_ok = False
            if not _is_int(in_idx) or not (0 <= in_idx < len(accessors)) or not valid_acc[in_idx]:
                msg = f"animations[{a_idx}].samplers[{s_idx}].input accessor {in_idx!r} is invalid."
                errors.append(msg)
                issues.append(msg)
                s_ok = False
            elif accessors[in_idx]["type"] != "SCALAR" or accessors[in_idx]["componentType"] != 5126:
                msg = f"animations[{a_idx}].samplers[{s_idx}].input must be a FLOAT SCALAR timestamp accessor."
                errors.append(msg)
                issues.append(msg)
                s_ok = False
            if not _is_int(out_idx) or not (0 <= out_idx < len(accessors)) or not valid_acc[out_idx]:
                msg = f"animations[{a_idx}].samplers[{s_idx}].output accessor {out_idx!r} is invalid."
                errors.append(msg)
                issues.append(msg)
                s_ok = False

            if not s_ok:
                any_anim_structural_error = True
                sampler_meta.append(None)
                continue

            in_acc = accessors[in_idx]
            out_acc = accessors[out_idx]
            times = _read_accessor_array(in_idx, accessors, buffer_views, buffer_data)
            t_min = None
            t_max = None
            if times is not None:
                if not np.isfinite(times).all():
                    msg = f"animations[{a_idx}].samplers[{s_idx}] has non-finite timestamps."
                    errors.append(msg)
                    issues.append(msg)
                    any_anim_structural_error = True
                    sampler_meta.append(None)
                    continue
                if len(times) > 1 and np.any(np.diff(times) < 0):
                    msg = f"animations[{a_idx}].samplers[{s_idx}] timestamps are not monotonically non-decreasing."
                    errors.append(msg)
                    issues.append(msg)
                    any_anim_structural_error = True
                    sampler_meta.append(None)
                    continue
                t_min = float(times[0])
                t_max = float(times[-1])
            elif isinstance(in_acc.get("min"), list) and in_acc["min"] and isinstance(in_acc.get("max"), list) and in_acc["max"]:
                t_min = float(in_acc["min"][0])
                t_max = float(in_acc["max"][0])

            sampler_meta.append(
                {
                    "input_count": in_acc["count"],
                    "output_count": out_acc["count"],
                    "output_type": out_acc["type"],
                    "interpolation": interp,
                    "t_min": t_min,
                    "t_max": t_max,
                }
            )

        targeted_nodes: set[int] = set()
        paths_used: set[str] = set()
        targets_skin = False
        a_min_t: float | None = None
        a_max_t: float | None = None
        max_keyframes = 0

        for c_idx, ch in enumerate(channels):
            if not isinstance(ch, dict):
                msg = f"animations[{a_idx}].channels[{c_idx}] must be an object."
                errors.append(msg)
                issues.append(msg)
                any_anim_structural_error = True
                continue
            s_idx = ch.get("sampler")
            target = ch.get("target")
            if not _is_int(s_idx) or not (0 <= s_idx < len(samplers_a)):
                msg = f"animations[{a_idx}].channels[{c_idx}].sampler {s_idx!r} is out of range."
                errors.append(msg)
                issues.append(msg)
                any_anim_structural_error = True
                continue
            if not isinstance(target, dict):
                msg = f"animations[{a_idx}].channels[{c_idx}].target must be an object."
                errors.append(msg)
                issues.append(msg)
                any_anim_structural_error = True
                continue
            tpath = target.get("path")
            if tpath == "pointer" and "KHR_animation_pointer" in ext_used:
                targeted_nodes.add(-1)   # moves a property named by the extension, not a node
                if sampler_meta[s_idx] and sampler_meta[s_idx]["t_max"] is not None:
                    a_min_t = min(sampler_meta[s_idx]["t_min"], sampler_meta[s_idx]["t_min"] if a_min_t is None else a_min_t)
                    a_max_t = max(sampler_meta[s_idx]["t_max"], sampler_meta[s_idx]["t_max"] if a_max_t is None else a_max_t)
                continue
            if tpath not in _ANIM_TARGET_TYPES:
                msg = f"animations[{a_idx}].channels[{c_idx}].target.path {tpath!r} is invalid."
                errors.append(msg)
                issues.append(msg)
                any_anim_structural_error = True
                continue
            paths_used.add(tpath)
            tnode = target.get("node")
            if tnode is not None:
                if not _is_int(tnode) or not (0 <= tnode < len(nodes)):
                    msg = f"animations[{a_idx}].channels[{c_idx}].target.node {tnode!r} is out of range."
                    errors.append(msg)
                    issues.append(msg)
                    any_anim_structural_error = True
                    continue
                targeted_nodes.add(tnode)
                if tnode in skin_joint_nodes:
                    targets_skin = True

            smeta = sampler_meta[s_idx]
            if smeta is not None:
                expected_type = _ANIM_TARGET_TYPES[tpath]
                if smeta["output_type"] != expected_type:
                    msg = (
                        f"animations[{a_idx}].channels[{c_idx}] targets '{tpath}' "
                        f"which requires {expected_type} output, got {smeta['output_type']}."
                    )
                    errors.append(msg)
                    issues.append(msg)
                    any_anim_structural_error = True
                mult = 3 if smeta["interpolation"] == "CUBICSPLINE" else 1
                if tpath == "weights":
                    m_count = 0
                    if tnode is not None and isinstance(nodes[tnode], dict):
                        m_idx = nodes[tnode].get("mesh")
                        if _is_int(m_idx) and 0 <= m_idx < len(mesh_morph_counts):
                            m_count = mesh_morph_counts[m_idx]
                    expected_out = smeta["input_count"] * mult * m_count if m_count else None
                    if expected_out is not None and smeta["output_count"] != expected_out:
                        msg = (
                            f"animations[{a_idx}].channels[{c_idx}] weights output count "
                            f"{smeta['output_count']} != expected {expected_out}."
                        )
                        errors.append(msg)
                        issues.append(msg)
                        any_anim_structural_error = True
                else:
                    expected_out = smeta["input_count"] * mult
                    if smeta["output_count"] != expected_out:
                        msg = (
                            f"animations[{a_idx}].channels[{c_idx}] output count "
                            f"{smeta['output_count']} != expected {expected_out}."
                        )
                        errors.append(msg)
                        issues.append(msg)
                        any_anim_structural_error = True

                max_keyframes = max(max_keyframes, smeta["input_count"])
                if smeta["t_min"] is not None and smeta["t_max"] is not None:
                    a_min_t = smeta["t_min"] if a_min_t is None else min(a_min_t, smeta["t_min"])
                    a_max_t = smeta["t_max"] if a_max_t is None else max(a_max_t, smeta["t_max"])

        duration = round(a_max_t - a_min_t, 6) if a_min_t is not None and a_max_t is not None else 0.0
        if not channels:
            issues.append("Animation has no channels.")
        elif not targeted_nodes:
            issues.append("Animation channels do not target any scene node.")
        if duration <= 0.0:
            issues.append("Animation has zero duration (no motion across frames).")
        if a_min_t is not None and a_min_t < 0.0:
            anim_warnings.append(
                f"Animation '{aname}' starts at negative timestamp {a_min_t:.3f}s; check bake start frame."
            )

        usable = (not issues) and bool(targeted_nodes) and duration > 0.0
        if usable:
            valid_anim_count += 1
        total_animated_channels += len(channels)
        anim_reports.append(
            {
                "index": a_idx,
                "name": aname,
                "channels": len(channels),
                "samplers": len(samplers_a),
                "targeted_nodes": len(targeted_nodes),
                "paths": sorted(paths_used),
                "start_seconds": round(a_min_t, 6) if a_min_t is not None else None,
                "end_seconds": round(a_max_t, 6) if a_max_t is not None else None,
                "duration_seconds": duration,
                "max_keyframes": max_keyframes,
                "targets_skin": targets_skin,
                "usable": usable,
                "issues": issues,
            }
        )

    if require_animation and len(animations) > 1:
        anim_warnings.append(
            f"GLB contains {len(animations)} animations; docs/artpipe/kinds/dirsprite.md recommends exporting one action per GLB for dirsprite clips."
        )
    if skins and valid_anim_count > 0 and not any(a["targets_skin"] for a in anim_reports if a["usable"]):
        anim_warnings.append(
            "GLB has skinning data, but usable animation channels do not target skin joints (rigid/object transform only)."
        )

    action_ready = valid_anim_count >= 1 and not any_anim_structural_error
    if action_ready:
        action_reason = (
            f"Found {valid_anim_count} usable animation track(s) with valid node targets and positive duration."
        )
        limitations.append(
            "Action readiness verifies glTF 2.0 track structure, targets, and positive duration, but does not run Blender's glTF importer or check deformation/foot sliding."
        )
    elif not animations:
        action_reason = (
            "GLB has no embedded animations; static meshes require rigging and an exported action before dirsprite clips."
        )
    elif any_anim_structural_error:
        action_reason = "Embedded animation tracks contain structural glTF errors."
    else:
        first_issue = next((iss for a in anim_reports for iss in a["issues"]), "No usable animation tracks found.")
        action_reason = f"Embedded animation is not action-ready: {first_issue}"

    warnings.extend(anim_warnings)

    if deep and not errors:
        import glb_faults
        wrong, odd, codes = glb_faults.find(doc, sections, valid_acc, buffer_data, node_matrices, parent_map, bounds_report,
                                            codes, {**totals, "triangles": total_triangles})
        errors += wrong
        warnings.extend(odd)

    # Helpful art-pipeline warnings
    if total_primitives > max(1, len(materials)) * 4:
        warnings.append(
            f"{total_primitives} primitives across {len(materials)} material(s): consider combining static parts by material to reduce draw calls."
        )
    if missing_normals:
        warnings.append(
            f"{missing_normals} primitive(s) omit NORMAL attributes (engines may compute flat normals)."
        )
    if missing_uvs_for_textured:
        warnings.append(
            f"{missing_uvs_for_textured} textured primitive(s) omit TEXCOORD_0."
        )
    if non_triangle_primitives:
        warnings.append(
            f"{non_triangle_primitives} non-triangle primitive(s) (points/lines) present."
        )
    if codes and check_quality:
        errors.append(f"{', '.join(sorted(codes))}: severe topology defects. See geometry.topology")
    topo_nonmanifold_edges = totals["nonmanifold_edges"]
    topo_degenerate_tris = totals["degenerate_triangles"]
    if topo_nonmanifold_edges > 0:
        warnings.append(
            f"Detected {topo_nonmanifold_edges} nonmanifold edge(s) across checked primitives; inspect mesh in Blender."
        )
    if topo_degenerate_tris > 0:
        warnings.append(
            f"Detected {topo_degenerate_tris} degenerate/zero-area triangle(s) across checked primitives."
        )

    # 9. Budget & Animation Requirement Enforcement
    effective_triangles = max(total_triangles, instanced_triangles)
    within_budget = None if max_triangles is None else effective_triangles <= max_triangles
    headroom = None if max_triangles is None else max_triangles - effective_triangles
    if max_triangles is not None and effective_triangles > max_triangles:
        if instanced_triangles > total_triangles:
            errors.append(
                f"Triangle budget exceeded: {instanced_triangles} instanced triangles "
                f"({total_triangles} unique mesh triangles) > max_triangles={max_triangles}. "
                f"Decimate meshes, reduce repeated instances, or raise max_triangles."
            )
        else:
            errors.append(
                f"Triangle budget exceeded: {total_triangles} triangles > max_triangles={max_triangles}. "
                f"Decimate geometry or raise max_triangles."
            )

    if require_animation and not action_ready:
        errors.append(
            f"Action readiness check failed (require_animation=true): {action_reason}"
        )

    report = {
        "ok": not errors,
        "codes": sorted(codes),
        "path": str(file_path),
        "asset": {
            "version": asset_version,
            "min_version": min_version,
            "generator": asset.get("generator"),
            "copyright": asset.get("copyright"),
        },
        "container": container,
        "self_contained": {
            "ok": not external_buffers and not external_images,
            "buffers": len(buffers),
            "data_uri_buffers": data_uri_buffers,
            "external_buffers": external_buffers,
            "images": len(images),
            "external_images": external_images,
        },
        "geometry": {
            "meshes": len(meshes),
            "primitives": total_primitives,
            "non_triangle_primitives": non_triangle_primitives,
            "vertices": total_vertices,
            "triangles": total_triangles,
            "instanced_triangles": instanced_triangles,
            "attributes": sorted(attributes_union),
            "draw_calls": draw_calls,
            "uv_coverage": uv_triangles / total_triangles if total_triangles else None,
            "sparse_accessors": sparse_accessors,
            "compressed_primitives": compressed_primitives,
            "topology": {
                "checked_primitives": topo_checked_primitives,
                "skipped_primitives": compressed_primitives,
                "max_edge_incidence": max_edge_incidence,
                **totals,
            },
        },
        "scene": {
            "scenes": len(scenes),
            "default_scene": default_scene_idx,
            "nodes": len(nodes),
            "mesh_nodes": mesh_node_count,
            "cameras": len(cameras),
        },
        "bounds": bounds_report,
        "materials": {
            "count": len(materials),
            "names": material_names,
            "alpha_modes": alpha_modes,
            "double_sided": double_sided_count,
            "unlit": unlit_count,
            "textures": len(textures),
        },
        "images": {
            "count": len(images),
            "total_bytes": total_image_bytes,
            "items": image_reports,
        },
        "extensions": {
            "used": ext_used,
            "required": ext_required,
        },
        "action_readiness": {
            "ready": action_ready,
            "required": require_animation,
            "reason": action_reason,
            "animation_count": len(animations),
            "valid_animation_count": valid_anim_count,
            "animated_channels": total_animated_channels,
            "skin_count": len(skins),
            "joint_count": total_joints,
            "skinned_primitives": skinned_primitives,
            "morph_target_primitives": morph_target_primitives,
            "animations": anim_reports,
            "warnings": anim_warnings,
        },
        "budget": {
            "max_triangles": max_triangles,
            "mesh_triangles": total_triangles,
            "instanced_triangles": instanced_triangles,
            "effective_triangles": effective_triangles,
            "within_budget": within_budget,
            "headroom": headroom,
        },
        "warnings": warnings,
        "errors": errors,
        "limitations": limitations,
    }
    if require_skin and not errors:
        try:
            if meshopt_compressed:
                raise ValueError("Decompress the mesh before checking skin weights")
            report["skin"] = _skin_metrics(nodes, visited_in_walk, skins, meshes, accessors,
                                           buffer_views, buffer_data, parent_map)
            if require_animation and not any(a["usable"] and a["targets_skin"] for a in anim_reports):
                raise ValueError("Expected animation targeting skin joints")
        except ValueError as exc:
            errors.append(str(exc))
            report["ok"] = False
    return report, errors


def inspect_glb(
    path: str | Path,
    max_triangles: int | None = None,
    require_animation: bool = False,
    require_skin: bool = False,
    *, allow_open: bool = False, check_quality: bool = True,
) -> dict:
    """Inspect a self-contained GLB 2.0 file and enforce optional budget and animation checks.

    Returns a structured report dict when valid and passing all checks.
    Raises FileNotFoundError if missing, or ValueError with actionable details on failure.
    """
    report, errors = _inspect(
        path,
        max_triangles=max_triangles,
        require_animation=require_animation,
        require_skin=require_skin,
        allow_open=allow_open, check_quality=check_quality,
    )
    if errors:
        raise ValueError("; ".join(errors))
    return report


FLAWS = {"MESH_TORN": ("open_edges",), "MESH_NONMANIFOLD": ("nonmanifold_edges", "max_edge_incidence"), "MESH_OVERLAP": ("duplicate_triangles",),
         "MESH_DEGENERATE": ("degenerate_triangles",), "MESH_WINDING": ("winding_conflicts",)}


def new_flaws(report, before) -> set[str]:
    """Quality codes of a report that the topology of its source does not explain."""
    after = report["geometry"]["topology"]
    return {c for c in report["codes"] if c not in FLAWS or any(after[f] > before[f] for f in FLAWS[c])}


def inspect_kept(path, sources, **options) -> tuple[dict, list[str], bool]:
    """Inspect a file made from `sources` without a new shape. Flaws of the mesh that the sources already had are no errors.

    Returns the report, the errors, and whether such flaws were let through.
    """
    report, errors = _inspect(path, **options)
    codes = set(report.get("codes", ()))
    if not errors or not codes or not codes <= FLAWS.keys():
        return report, errors, False
    now = report["geometry"]["topology"]
    old = [_inspect(s, check_quality=False)[0]["geometry"]["topology"] for s in sources]
    fields = [f for code in codes for f in FLAWS[code]]
    if any(now[f] > (max if f == "max_edge_incidence" else sum)(o[f] for o in old) for f in fields):
        return report, errors, False
    return *_inspect(path, **options, check_quality=False), True


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def glbcheck(job: dict, dest: Path, resolve, render, *, topology_check=None) -> Path:
    """Artpipe step kind 'glbcheck': read-only GLB 2.0 inspection and budget check."""
    del render  # Read-only offline check; never submits ComfyUI renders.
    validate(job)
    if not job.get("input"):
        raise ValueError("glbcheck: missing required 'input' path")
    source = resolve(job["input"])
    out = Path(dest) / "glbcheck.json"
    max_triangles = job.get("max_triangles")
    require_animation = job.get("require_animation", False)
    try:
        report, errors = _inspect(
            source,
            max_triangles=max_triangles,
            require_animation=require_animation,
            require_skin=job.get("require_skin", False),
            allow_open=job.get("allow_open", False),
            check_quality=False,
            deep=topology_check is None,  # rig and retarget answer only for what they changed
        )
        if topology_check is not None and not errors:
            report["codes"] = sorted(topology_check(report))
            if report["codes"]:
                errors.append(f"{', '.join(report['codes'])}: see geometry.topology")
                report["ok"] = False
    except ValueError as exc:
        _write_json(
            out,
            {
                "ok": False,
                "path": str(source),
                "errors": [str(exc)],
                "budget": {"max_triangles": max_triangles},
                "action_readiness": {"ready": False, "required": require_animation},
                "limitations": [
                    "Container parsing failed before geometry and animation inspection could run."
                ],
            },
        )
        raise
    if "compare" in job and not errors:
        import model_exchange
        try:
            report["exchange"] = model_exchange.exchange(
                job, Path(dest), Path(source), candidate=Path(resolve(job["compare"])), inspection=report)
        except (ValueError, OSError, RuntimeError) as exc:
            report["ok"] = False
            report["errors"].append(f"Comparison failed: {exc}")
            _write_json(out, report)
            raise
    _write_json(out, report)
    if errors:
        if report["codes"]:
            from mesh_quality import QualityError
            raise QualityError(report["codes"], "See glbcheck.json for topology and other errors")
        raise ValueError("; ".join(errors))
    return out

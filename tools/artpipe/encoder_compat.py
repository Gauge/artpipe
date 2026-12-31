"""Layer-shape compatibility checks and encoder selection for multi-part diffusion models.

Pure Python stdlib (no torch/numpy) so `./art check`, `plan`, `doctor`, `derive`, and `model_fetch`
inspect `.safetensors` and `.gguf` headers in under a millisecond with negligible memory.

Every decision comes from tensor shapes inside the weight files themselves, never from filenames
or profile names.
"""

from __future__ import annotations

import json
import struct
from functools import lru_cache
from pathlib import Path
from typing import Any


_MAX_SAFETENSORS_HEADER = 64 * 1024 * 1024  # 64 MiB safety cap
_MAX_GGUF_ARRAY = 2_000_000  # entries; real vocabularies hold a few hundred thousand
_MIN_WIDTH = 64  # packed 4-bit weights are stored as [N, 1]; such a shape says nothing about the layer
# Width of a plain `txt_in` and how many encoder layers it stacks. Another width may be a stack nobody
# has described yet, so it is unknown and never refused.
_TXT_IN_STACK = {
    3584: 1,   # Qwen Image Edit / Layered
    4096: 1,   # Flux.1, Chroma
    7680: 3,   # FLUX.2 Klein 4B, 3x2560
    12288: 3,  # FLUX.2 Klein 9B, 3x4096
    15360: 3,  # FLUX.2 Dev, 3x5120
    20480: 8,  # FLUX.3 Klein, 8x2560
}
_GGUF_MAGIC = b"GGUF"
_GGUF_SCALAR_SIZES = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}


def _read_safetensors_shapes(path: Path) -> dict[str, tuple[int, ...]]:
    with path.open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) < 8:
            return {}
        hlen = struct.unpack("<Q", raw_len)[0]
        if hlen == 0 or hlen > _MAX_SAFETENSORS_HEADER:
            return {}
        raw = f.read(hlen)
        if len(raw) < hlen:
            return {}
    try:
        header = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return {}
    if not isinstance(header, dict):
        return {}
    shapes: dict[str, tuple[int, ...]] = {}
    for key, meta in header.items():
        if key == "__metadata__" or not isinstance(meta, dict):
            continue
        sh = meta.get("shape")
        if isinstance(sh, list) and all(type(v) is int and v > 0 for v in sh):
            shapes[key] = tuple(sh)
    return shapes


def _gguf_read_str(f) -> str:
    raw = f.read(8)
    if len(raw) < 8:
        raise EOFError("truncated gguf string length")
    n = struct.unpack("<Q", raw)[0]
    if n > 4 * 1024 * 1024:
        raise ValueError("gguf string too large")
    data = f.read(n)
    if len(data) < n:
        raise EOFError("truncated gguf string")
    return data.decode("utf-8", errors="replace")


def _gguf_skip_or_read_value(f, vtype: int, *, want_int: bool = False):
    if vtype in _GGUF_SCALAR_SIZES:
        sz = _GGUF_SCALAR_SIZES[vtype]
        raw = f.read(sz)
        if len(raw) < sz:
            raise EOFError("truncated gguf scalar")
        if want_int and vtype in (4, 5, 10, 11):
            fmt = {4: "<I", 5: "<i", 10: "<Q", 11: "<q"}[vtype]
            return struct.unpack(fmt, raw)[0]
        return None
    if vtype == 8:  # STRING
        _gguf_read_str(f)
        return None
    if vtype == 9:  # ARRAY
        raw = f.read(12)
        if len(raw) < 12:
            raise EOFError("truncated gguf array header")
        elem_type, count = struct.unpack("<IQ", raw)
        if count > _MAX_GGUF_ARRAY or elem_type == 9:
            raise ValueError("unbelievable gguf array")
        if elem_type in _GGUF_SCALAR_SIZES:
            f.seek(_GGUF_SCALAR_SIZES[elem_type] * count, 1)
        else:
            for _ in range(count):
                _gguf_skip_or_read_value(f, elem_type)
        return None
    raise ValueError(f"unsupported gguf value type {vtype}")


def _read_gguf_info(path: Path) -> tuple[dict[str, tuple[int, ...]], dict[str, int]]:
    """Parse GGUF header metadata ints (`*.embedding_length`) and tensor shapes (converted to PyTorch order)."""
    shapes: dict[str, tuple[int, ...]] = {}
    meta_ints: dict[str, int] = {}
    try:
        with path.open("rb") as f:
            if f.read(4) != _GGUF_MAGIC:
                return {}, {}
            ver_raw = f.read(4)
            if len(ver_raw) < 4:
                return {}, {}
            version = struct.unpack("<I", ver_raw)[0]
            if version not in (2, 3):
                return {}, {}
            counts = f.read(16)
            if len(counts) < 16:
                return {}, {}
            n_tensors, n_kv = struct.unpack("<QQ", counts)
            if n_tensors > 200_000 or n_kv > 100_000:
                return {}, {}
            for _ in range(n_kv):
                key = _gguf_read_str(f)
                vt_raw = f.read(4)
                if len(vt_raw) < 4:
                    break
                vtype = struct.unpack("<I", vt_raw)[0]
                want = key.endswith(".embedding_length")
                val = _gguf_skip_or_read_value(f, vtype, want_int=want)
                if want and isinstance(val, int) and val > 0:
                    meta_ints[key] = val
            for _ in range(n_tensors):
                tname = _gguf_read_str(f)
                nd_raw = f.read(4)
                if len(nd_raw) < 4:
                    break
                ndims = struct.unpack("<I", nd_raw)[0]
                if ndims > 8:
                    break
                dims_raw = f.read(8 * ndims)
                if len(dims_raw) < 8 * ndims:
                    break
                # GGUF stores dimensions reversed relative to PyTorch (ne0 = innermost / in_features)
                ggml_dims = struct.unpack(f"<{ndims}Q", dims_raw)
                shapes[tname] = tuple(reversed(ggml_dims))
                f.seek(12, 1)  # ggml_type (u32) + offset (u64)
    except (EOFError, ValueError, struct.error):
        return shapes, meta_ints
    return shapes, meta_ints


@lru_cache(maxsize=64)
def _header_shapes(path: str, stamp: tuple[int, int, int]) -> tuple[dict[str, tuple[int, ...]], dict[str, int]]:
    p = Path(path)
    if p.suffix.lower() == ".safetensors":
        return _read_safetensors_shapes(p), {}
    return _read_gguf_info(p)


def read_header_shapes(path: Path | str) -> tuple[dict[str, tuple[int, ...]], dict[str, int]]:
    """Return `(tensor_shapes, metadata_ints)` from a `.safetensors` or `.gguf` file header.

    A file that is absent, unreadable, cut off or false gives empty results, never an error: whether it is
    whole is the installation check's question. An unchanged file is read once per process.
    """
    p = Path(path)
    if p.suffix.lower() not in (".safetensors", ".gguf"):
        return {}, {}
    try:
        if not p.is_file():
            return {}, {}
        st = p.stat()
        return _header_shapes(str(p), (st.st_ino, st.st_size, st.st_mtime_ns))
    except (OSError, RecursionError):
        return {}, {}


def _strip_prefix(name: str) -> str:
    for pref in ("model.diffusion_model.", "diffusion_model.", "model.", "net."):
        if name.startswith(pref):
            return name[len(pref):]
    return name


def _find_2d_layer(shapes: dict[str, tuple[int, ...]], candidates: tuple[str, ...]) -> tuple[str, tuple[int, int]] | None:
    stripped = {_strip_prefix(k): (k, sh) for k, sh in shapes.items()
                if len(sh) == 2 and min(sh) >= _MIN_WIDTH}
    for cand in candidates:
        if cand in stripped:
            orig, sh = stripped[cand]
            return orig, (int(sh[0]), int(sh[1]))
    return None


def denoiser_text_requirement(path: Path | str) -> dict[str, Any] | None:
    """Infer text-conditioning input width and expected encoder hidden size from the denoiser's own layers.

    Returns a dict `{layer, expected_dim, layer_mult, expected_encoder_dim, pooled_dim}` or `None`
    when the file does not expose a recognized text-conditioning projection layer.
    """
    shapes, _ = read_header_shapes(path)
    if not shapes:
        return None

    # Optional pooled CLIP-L projection (Flux.1 dual encoder)
    pooled_hit = _find_2d_layer(shapes, ("vector_in.in_layer.weight",))
    pooled_dim = pooled_hit[1][1] if pooled_hit else None

    # 1. Standard Flux / Klein / Chroma / Qwen-Image `txt_in.weight` ([out_dim, in_dim])
    hit = _find_2d_layer(shapes, ("txt_in.weight",))
    if hit:
        layer, (out_dim, in_dim) = hit
        mult = _TXT_IN_STACK.get(in_dim)
        if mult is None:
            return None
        return {
            "layer": layer,
            "out_dim": out_dim,
            "expected_dim": in_dim,
            "layer_mult": mult,
            "expected_encoder_dim": in_dim // mult,
            "pooled_dim": pooled_dim,
        }

    # 2. Qwen-Image 2.1 (`txt_in.in_layer.weight`)
    hit = _find_2d_layer(shapes, ("txt_in.in_layer.weight",))
    if hit:
        layer, (out_dim, in_dim) = hit
        return {
            "layer": layer,
            "out_dim": out_dim,
            "expected_dim": in_dim,
            "layer_mult": 1,
            "expected_encoder_dim": in_dim,
            "pooled_dim": pooled_dim,
        }

    # 3. Z-Image / Ming (`cap_embedder.1.weight`)
    hit = _find_2d_layer(shapes, ("cap_embedder.1.weight",))
    if hit:
        layer, (out_dim, in_dim) = hit
        return {
            "layer": layer,
            "out_dim": out_dim,
            "expected_dim": in_dim,
            "layer_mult": 1,
            "expected_encoder_dim": in_dim,
            "pooled_dim": None,
        }

    # 4. Wan 2.1 / 2.2 / VACE / TI2V (`text_embedding.0.weight`)
    hit = _find_2d_layer(shapes, ("text_embedding.0.weight",))
    if hit:
        layer, (out_dim, in_dim) = hit
        return {
            "layer": layer,
            "out_dim": out_dim,
            "expected_dim": in_dim,
            "layer_mult": 1,
            "expected_encoder_dim": in_dim,
            "pooled_dim": None,
        }

    # 5. Anima (`llm_adapter.blocks.0.cross_attn.k_proj.weight`)
    hit = _find_2d_layer(shapes, ("llm_adapter.blocks.0.cross_attn.k_proj.weight",))
    if hit:
        layer, (out_dim, in_dim) = hit
        return {
            "layer": layer,
            "out_dim": out_dim,
            "expected_dim": in_dim,
            "layer_mult": 1,
            "expected_encoder_dim": in_dim,
            "pooled_dim": None,
        }

    # 6. Krea 2 (`txtfusion.layerwise_blocks.0.attn.wq.weight`)
    hit = _find_2d_layer(shapes, ("txtfusion.layerwise_blocks.0.attn.wq.weight",))
    if hit:
        layer, (out_dim, in_dim) = hit
        return {
            "layer": layer,
            "out_dim": out_dim,
            "expected_dim": in_dim,
            "layer_mult": 1,
            "expected_encoder_dim": in_dim,
            "pooled_dim": None,
        }

    return None


def encoder_hidden_dim(path: Path | str) -> int | None:
    """Infer the hidden output dimension of a text encoder strictly from its own layers/header."""
    shapes, meta_ints = read_header_shapes(path)
    for k, val in meta_ints.items():
        if k.endswith(".embedding_length") and val > 0:
            return int(val)
    if not shapes:
        return None

    # 1D final-norm tensors give hidden dim unambiguously
    for norm_key in (
        "model.norm.weight",
        "model.language_model.norm.weight",
        "encoder.final_layer_norm.weight",
        "text_model.final_layer_norm.weight",
        "output_norm.weight",
        "norm.weight",
    ):
        sh = shapes.get(norm_key)
        if sh and len(sh) == 1 and sh[0] >= _MIN_WIDTH:
            return int(sh[0])

    # 2D token embedding tables: [vocab_size, hidden_dim] (hidden_dim is the smaller dimension)
    for emb_key in (
        "model.embed_tokens.weight",
        "model.language_model.embed_tokens.weight",
        "thinker.embed_tokens.weight",
        "encoder.embed_tokens.weight",
        "shared.weight",
        "text_model.embeddings.token_embedding.weight",
        "token_embd.weight",
    ):
        sh = shapes.get(emb_key)
        if sh and len(sh) == 2 and min(sh) >= _MIN_WIDTH:
            return int(min(sh))

    return None


def encoder_kind(path: Path | str) -> tuple[bool, ...] | None:
    """What tells encoders of equal width apart: T5 blocks, query norm, query bias, Gemma's extra norm, a vision part.

    T5-XXL and Qwen3 8B are both 4096 wide, so width alone cannot choose a file.
    """
    shapes, _ = read_header_shapes(path)
    if not shapes:
        return None
    return (
        any(k.startswith(("encoder.block.", "enc.blk.")) for k in shapes),
        any(k.endswith(("layers.0.self_attn.q_norm.weight", "blk.0.attn_q_norm.weight")) for k in shapes),
        any(k.endswith(("layers.0.self_attn.q_proj.bias", "blk.0.attn_q.bias")) for k in shapes),
        any(k.endswith(("layers.0.post_feedforward_layernorm.weight", "blk.0.post_ffw_norm.weight")) for k in shapes),
        any(k.startswith(("visual.", "model.visual.")) for k in shapes),
    )


def _resolve_slot_path(home: Path, slot: str, rel_val: str, family: str) -> Path:
    import model_profiles
    from paths import loader_path

    return loader_path(Path(home), model_profiles.relative_file(slot, rel_val, family))


def check_profile_pair(
    name: str,
    profile: dict[str, Any],
    *,
    home: Path | None = None,
) -> str | None:
    """Return one plain sentence refusing an incompatible denoiser/encoder pair, or `None` if compatible.

    Checks actual tensor shapes inside the installed denoiser and encoder files. If either file is not
    installed yet or does not expose a recognized text layer, returns `None` (missing files are reported
    by installation checks).
    """
    import paths as art_paths

    files = profile.get("files")
    if not isinstance(files, dict):
        return None
    if "denoiser" not in files:
        return None
    enc_slot = "encoder" if "encoder" in files else ("t5" if "t5" in files else None)
    if enc_slot is None:
        return None

    base_home = Path(home) if home is not None else art_paths.runtime_home
    family = str(profile.get("family") or "")
    den_rel = files["denoiser"]
    enc_rel = files[enc_slot]
    den_path = _resolve_slot_path(base_home, "denoiser", den_rel, family)
    enc_path = _resolve_slot_path(base_home, enc_slot, enc_rel, family)
    if not (den_path.is_file() and enc_path.is_file()):
        return None

    req = denoiser_text_requirement(den_path)
    enc_dim = encoder_hidden_dim(enc_path)
    if req is None or enc_dim is None:
        return None

    mult = int(req["layer_mult"])
    produced = enc_dim * mult
    expected = int(req["expected_dim"])
    if produced != expected:
        need_enc = int(req["expected_encoder_dim"])
        mult_note = f"{mult}x{need_enc}" if mult > 1 else str(need_enc)
        got_note = f"{mult}x{enc_dim}" if mult > 1 else str(enc_dim)
        return (
            f"Model '{name}' cannot run because denoiser '{den_rel}' expects {expected}-wide text "
            f"conditioning ({mult_note}) at {req['layer']}, while encoder '{enc_rel}' produces "
            f"{produced} ({got_note})."
        )
    return None


def check_selected_profiles(
    selected: dict[str, dict[str, Any]] | None,
    *,
    home: Path | None = None,
) -> dict[str, str]:
    """Return `{model_name: refusal_sentence}` for every incompatible multi-part model in `selected`."""
    if not selected:
        return {}
    bad: dict[str, str] = {}
    for name, prof in selected.items():
        if not isinstance(prof, dict):
            continue
        err = check_profile_pair(name, prof, home=home)
        if err:
            bad[name] = err
    return bad


def matching_encoder_for_denoiser(
    denoiser_path: Path | str,
    family: str,
    *,
    home: Path | None = None,
    fallback_encoder: str | None = None,
) -> tuple[str | None, dict[str, Any]]:
    """Select an encoder file whose own layers match `denoiser_path`'s required text width.

    Returns `(encoder_rel_file, extra_meta)` where `extra_meta` may include `precision` and `pin`
    copied from the matching profile when available. Never guesses from model filenames.
    """
    import model_profiles
    import paths as art_paths

    base_home = Path(home) if home is not None else art_paths.runtime_home
    req = denoiser_text_requirement(denoiser_path)
    if req is None:
        return fallback_encoder, {}

    need_dim = int(req["expected_encoder_dim"])

    # 1. If the inherited fallback encoder is installed and its own layers already match, keep it.
    kinds: set[tuple[bool, ...] | None] = set()
    if fallback_encoder:
        fb_path = _resolve_slot_path(base_home, "encoder", fallback_encoder, family)
        if fb_path.is_file() and encoder_hidden_dim(fb_path) == need_dim:
            return fallback_encoder, {}
        kinds.add(encoder_kind(fb_path))

    # 2. The family's own profile, then shipped and local ones whose encoder file is installed and matches `need_dim`.
    for pname in dict.fromkeys((*(n for n in model_profiles.BASE if n == family), *model_profiles._profile_names())):
        try:
            prof = model_profiles.metadata(pname)
        except Exception:  # noqa: BLE001
            continue
        if prof.get("family") != family:
            continue
        enc_val = (prof.get("files") or {}).get("encoder")
        if not enc_val:
            continue
        enc_path = _resolve_slot_path(base_home, "encoder", enc_val, family)
        kinds.add(encoder_kind(enc_path))
        if enc_path.is_file() and encoder_hidden_dim(enc_path) == need_dim:
            extra: dict[str, Any] = {}
            if isinstance(prof.get("precision"), dict) and "encoder" in prof["precision"]:
                extra["precision"] = prof["precision"]["encoder"]
            if isinstance(prof.get("pins"), dict) and "encoder" in prof["pins"]:
                extra["pin"] = dict(prof["pins"]["encoder"])
            return enc_val, extra

    # 3. Any installed text encoder of that width and of a kind this family already uses. Without an installed
    # encoder to compare with, nothing is guessed.
    kinds.discard(None)
    if not kinds:
        return fallback_encoder, {}
    enc_roots = [base_home / "comfyui/models/text_encoders", base_home / "models/text_encoders"]
    if shared_enc := art_paths.shared_models(base_home, "text_encoders"):
        enc_roots.append(shared_enc)
    seen_roots: set[Path] = set()
    for enc_root in enc_roots:
        try:
            r_res = enc_root.resolve()
        except OSError:
            continue
        if r_res in seen_roots or not enc_root.is_dir():
            continue
        seen_roots.add(r_res)
        for cand in sorted(enc_root.rglob("*")):
            if not cand.is_file() or cand.suffix.lower() not in (".safetensors", ".gguf"):
                continue
            if encoder_hidden_dim(cand) == need_dim and encoder_kind(cand) in kinds:
                return cand.relative_to(enc_root).as_posix(), {}

    return fallback_encoder, {}

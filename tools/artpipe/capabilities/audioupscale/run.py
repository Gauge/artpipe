"""CPU neural audio bandwidth extension (8-24 kHz -> 44.1/48 kHz) via NovaSR."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import wave

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

import paths as art_paths

NOVASR_REL = Path("novasr/NovaSR.safetensors")
NOVASR_BYTES = 47984
NOVASR_SHA256 = "54596fbab5118aee5010eea5ffe20f50fce3e094aa846f7afadda152e3777ebe"

REQUIRED_SHAPES: dict[str, tuple[int, ...]] = {
    "dec.conv_pre.weight": (32, 1, 7),
    "dec.conv_pre.bias": (32,),
    "dec.resblocks.0.convs1.0.weight": (32, 32, 11),
    "dec.resblocks.0.convs1.0.bias": (32,),
    "dec.resblocks.0.convs2.0.weight": (32, 32, 11),
    "dec.resblocks.0.convs2.0.bias": (32,),
    "dec.resblocks.0.activations.0.act.alpha": (32,),
    "dec.resblocks.0.activations.0.act.beta": (32,),
    "dec.resblocks.0.activations.0.upsample.filter": (1, 1, 12),
    "dec.resblocks.0.activations.0.downsample.lowpass.filter": (1, 1, 12),
    "dec.resblocks.0.activations.1.act.alpha": (32,),
    "dec.resblocks.0.activations.1.act.beta": (32,),
    "dec.resblocks.0.activations.1.upsample.filter": (1, 1, 12),
    "dec.resblocks.0.activations.1.downsample.lowpass.filter": (1, 1, 12),
    "dec.conv_post.weight": (1, 32, 7),
}


def _model_roots() -> list[Path]:
    dev = os.environ.get("ARTPIPE_DEV_ROOT")
    dev_roots = [Path(dev) / "models", Path(dev) / "runtime/weights/models"] if dev else []
    extra = [Path(p) for p in os.environ.get("ARTPIPE_EXTRA_MODELS", "").split(os.pathsep) if p]
    roots = [
        *dev_roots,
        *extra,
        Path(art_paths.runtime_home) / "models",
        Path(art_paths.code_root) / "models",
    ]
    seen: list[Path] = []
    for r in roots:
        if r not in seen:
            seen.append(r)
    return seen


def find_weights() -> Path:
    for root in _model_roots():
        cand = root / NOVASR_REL
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"NovaSR weights not found at models/{NOVASR_REL.as_posix()} "
        "(48 KB, Apache-2.0). Run ./art install --job JOB"
    )


def load_novasr_safetensors(path: Path, *, expected_sha256: str | None = NOVASR_SHA256) -> dict[str, np.ndarray]:
    """Read and verify NovaSR `.safetensors` directly into float32 NumPy arrays (no pickle, no Torch)."""
    if path.suffix.lower() != ".safetensors":
        raise ValueError(f"Refusing non-safetensors weight file: {path.name}")
    raw = path.read_bytes()
    if expected_sha256 is not None:
        digest = hashlib.sha256(raw).hexdigest()
        if digest != expected_sha256:
            raise ValueError(f"NovaSR SHA-256 mismatch for {path}: expected {expected_sha256}, got {digest}")
    if len(raw) < 16:
        raise ValueError("Truncated safetensors file")
    header_len = struct.unpack("<Q", raw[:8])[0]
    if header_len <= 0 or 8 + header_len > len(raw):
        raise ValueError("Invalid safetensors header length")
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    payload = memoryview(raw)[8 + header_len :]
    dtypes = {"F16": np.dtype("<f2"), "F32": np.dtype("<f4")}
    tensors: dict[str, np.ndarray] = {}
    for key, expected_shape in REQUIRED_SHAPES.items():
        meta = header.get(key)
        if not isinstance(meta, dict):
            raise ValueError(f"Missing tensor {key!r} in NovaSR safetensors")
        dt = dtypes.get(meta.get("dtype", ""))
        if dt is None:
            raise ValueError(f"Unsupported tensor dtype {meta.get('dtype')!r} for {key}")
        shape = tuple(int(x) for x in meta.get("shape", ()))
        if shape != expected_shape:
            raise ValueError(f"Unexpected shape for {key}: expected {expected_shape}, got {shape}")
        start, end = (int(x) for x in meta["data_offsets"])
        if start < 0 or end > len(payload) or (end - start) != int(np.prod(shape)) * dt.itemsize:
            raise ValueError(f"Invalid data_offsets for {key}")
        arr = np.frombuffer(payload[start:end], dtype=dt).reshape(shape).astype(np.float32, copy=True)
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite weights in {key}")
        tensors[key] = arr
    return tensors


def _conv1d_same(inp: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    """Fast BLAS GEMM 1D convolution with symmetric zero padding (k // 2)."""
    cout, cin, k = weight.shape
    t_len = inp.shape[1]
    pad = k // 2
    xp = np.pad(inp, ((0, 0), (pad, pad)), mode="constant")
    win = np.lib.stride_tricks.sliding_window_view(xp, k, axis=1)  # (Cin, T, K)
    cols = np.ascontiguousarray(win.transpose(0, 2, 1)).reshape(cin * k, t_len)
    out = weight.reshape(cout, cin * k) @ cols
    if bias is not None:
        out = out + bias[:, None]
    return out


def _act1d(z: np.ndarray, sd: dict[str, np.ndarray], idx: int) -> np.ndarray:
    """BigVGAN anti-aliased 2x polyphase upsample -> SnakeBeta -> 2x lowpass downsample."""
    uf = sd[f"dec.resblocks.0.activations.{idx}.upsample.filter"][0, 0] * 2.0  # (12,)
    zp = np.pad(z, ((0, 0), (5, 5)), mode="edge")
    k_even = np.ascontiguousarray(uf[0::2][::-1])
    k_odd = np.ascontiguousarray(uf[1::2][::-1])
    zpp = np.pad(zp, ((0, 0), (5, 5)), mode="constant")
    win = np.lib.stride_tricks.sliding_window_view(zpp, 6, axis=1)  # (C, N+15, 6)
    y = np.empty((z.shape[0], 2 * win.shape[1]), dtype=np.float32)
    y[:, 0::2] = win @ k_even
    y[:, 1::2] = win @ k_odd
    z_up = y[:, 15:-15]
    a = np.exp(sd[f"dec.resblocks.0.activations.{idx}.act.alpha"])[:, None]
    b = np.exp(sd[f"dec.resblocks.0.activations.{idx}.act.beta"])[:, None]
    z_act = z_up + (1.0 / (b + 1e-9)) * np.square(np.sin(a * z_up))
    df = np.ascontiguousarray(sd[f"dec.resblocks.0.activations.{idx}.downsample.lowpass.filter"][0, 0])
    z_dn_pad = np.pad(z_act, ((0, 0), (5, 6)), mode="edge")
    win_dn = np.lib.stride_tricks.sliding_window_view(z_dn_pad, 12, axis=1)[:, ::2, :]
    return win_dn @ df


def _novasr_chunk_16k_to_48k(mono16: np.ndarray, sd: dict[str, np.ndarray]) -> np.ndarray:
    """Run one mono 16 kHz float32 chunk -> 48 kHz float32 (`3 * len(mono16)`)."""
    n = len(mono16)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    # The biases make a click where zero padding starts and a constant offset in silence. So the ends get real
    # silence, which is cut off again, and what the model says about silence is taken away.
    quiet = 64
    mono16, n = np.pad(mono16.astype(np.float32, copy=False), quiet), n + 2 * quiet
    x = _conv1d_same(mono16[None, :], sd["dec.conv_pre.weight"], sd["dec.conv_pre.bias"])
    idx_f = (np.arange(3 * n, dtype=np.float32) + 0.5) * (1.0 / 3.0) - 0.5
    idx_f = np.clip(idx_f, 0.0, max(n - 1, 0))
    i0 = np.floor(idx_f).astype(np.int64)
    i1 = np.minimum(i0 + 1, max(n - 1, 0))
    w1 = (idx_f - i0)[None, :]
    x = x[:, i0] * (1.0 - w1) + x[:, i1] * w1
    xt = _act1d(x, sd, 0)
    xt = _conv1d_same(xt, sd["dec.resblocks.0.convs1.0.weight"], sd["dec.resblocks.0.convs1.0.bias"])
    xt = _act1d(xt, sd, 1)
    xt = _conv1d_same(xt, sd["dec.resblocks.0.convs2.0.weight"], sd["dec.resblocks.0.convs2.0.bias"])
    x = x + xt
    x = _conv1d_same(x, sd["dec.conv_post.weight"], None)
    y = np.tanh(x[0])
    return (y - y[3 * quiet // 2])[3 * quiet:-3 * quiet]


def novasr_16k_to_48k(mono16: np.ndarray, sd: dict[str, np.ndarray], *, chunk_16k: int = 160000, overlap_16k: int = 1024) -> np.ndarray:
    """Chunked 16 kHz -> 48 kHz inference with smooth overlap-add so RAM stays bounded on long files."""
    total = len(mono16)
    if total <= chunk_16k:
        return _novasr_chunk_16k_to_48k(mono16, sd)
    out = np.zeros(3 * total, dtype=np.float32)
    step = chunk_16k - overlap_16k
    fade_len = 3 * overlap_16k
    fade_in = np.linspace(0.0, 1.0, fade_len, endpoint=False, dtype=np.float32)
    pos = 0
    while pos < total:
        end = min(total, pos + chunk_16k)
        pad_left = overlap_16k // 2 if pos > 0 else 0
        pad_right = overlap_16k // 2 if end < total else 0
        s0 = max(0, pos - pad_left)
        s1 = min(total, end + pad_right)
        y_seg = _novasr_chunk_16k_to_48k(mono16[s0:s1], sd)
        # Drop extra guard halo outside overlap window
        if pos == 0:
            out[: 3 * end] = y_seg[: 3 * end]
        else:
            # Crossfade over [pos, pos + overlap_16k) in 48 kHz coordinates
            ov_start_16 = pos
            ov_end_16 = min(total, pos + overlap_16k)
            ov_n48 = 3 * (ov_end_16 - ov_start_16)
            seg_off = 3 * (ov_start_16 - s0)
            w = fade_in[:ov_n48]
            out[3 * ov_start_16 : 3 * ov_end_16] = (
                out[3 * ov_start_16 : 3 * ov_end_16] * (1.0 - w)
                + y_seg[seg_off : seg_off + ov_n48] * w
            )
            if end > ov_end_16:
                rem_off = seg_off + ov_n48
                rem_n48 = 3 * (end - ov_end_16)
                out[3 * ov_end_16 : 3 * end] = y_seg[rem_off : rem_off + rem_n48]
        if end >= total:
            break
        pos += step
    return out


def _resample_exact(samples: np.ndarray, src_rate: int, dst_rate: int, target_frames: int) -> np.ndarray:
    if src_rate == dst_rate:
        y = samples.astype(np.float32, copy=True)
    else:
        g = math.gcd(int(src_rate), int(dst_rate))
        y = resample_poly(samples.astype(np.float32, copy=False), dst_rate // g, src_rate // g, axis=0).astype(np.float32)
    if len(y) >= target_frames:
        return y[:target_frames]
    pad = np.zeros((target_frames - len(y), samples.shape[1]), dtype=np.float32)
    return np.concatenate([y, pad], axis=0)


def _read_audio(path: Path) -> tuple[np.ndarray, int]:
    """Decode mono/stereo audio to float32 [-1, 1] array (frames, channels) and sample rate."""
    try:
        with wave.open(str(path), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            nf = wf.getnframes()
            comp = wf.getcomptype()
            if comp == "NONE" and sw == 2 and ch in (1, 2):
                raw = wf.readframes(nf)
                pcm = np.frombuffer(raw, dtype="<i2").reshape(-1, ch)
                return (pcm.astype(np.float32) / 32768.0), int(sr)
    except wave.Error:
        pass
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=sample_rate,channels", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    streams = json.loads(probe.stdout).get("streams") or []
    if not streams:
        raise ValueError(f"No audio stream found in {path.name}")
    sr = int(streams[0]["sample_rate"])
    ch = max(1, min(2, int(streams[0]["channels"])))
    dec = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
         "-f", "f32le", "-ac", str(ch), "-ar", str(sr), "pipe:1"],
        capture_output=True, check=True,
    )
    samples = np.frombuffer(dec.stdout, dtype="<f4").reshape(-1, ch).copy()
    return samples, sr


def _highband_dbfs(samples_48k: np.ndarray, cutoff_hz: float = 8500.0) -> float:
    if len(samples_48k) < 64:
        return -120.0
    sos = butter(4, cutoff_hz, btype="highpass", fs=48000.0, output="sos")
    hi = sosfiltfilt(sos, samples_48k, axis=0, padlen=min(24, len(samples_48k) - 1))
    rms = float(np.sqrt(np.mean(hi * hi)))
    return round(20.0 * math.log10(max(rms, 1e-6)), 2)


def upscale_audio(
    samples: np.ndarray,
    in_rate: int,
    sd: dict[str, np.ndarray],
    *,
    out_rate: int = 48000,
    band_merge: bool = True,
    crossover_hz: float = 7400.0,
    high_gain_db: float = 0.0,
    peak_dbfs: float = -1.0,
) -> tuple[np.ndarray, dict]:
    if samples.ndim != 2 or samples.shape[1] not in (1, 2):
        raise ValueError("audioupscale expects mono or stereo audio")
    if len(samples) < 16:
        raise ValueError("Audio clip is too short to upscale (<16 frames)")
    if in_rate < 4000 or in_rate > 192000:
        raise ValueError(f"Unsupported input sample rate: {in_rate} Hz")

    channels = samples.shape[1]
    in_peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
    input_gain = 1.0
    if 1e-4 < in_peak < 0.08:
        input_gain = min(0.5 / in_peak, 100.0)
        samples = (samples * input_gain).astype(np.float32)
    n_16k = max(8, int(round(len(samples) * 16000.0 / in_rate)))
    n_48k = 3 * n_16k
    n_out = max(1, int(round(len(samples) * float(out_rate) / in_rate)))

    x_16k = _resample_exact(samples, in_rate, 16000, n_16k)
    base_48k = _resample_exact(samples, in_rate, 48000, n_48k)
    nova_cols = [novasr_16k_to_48k(x_16k[:, ch], sd) for ch in range(channels)]
    for ch, column in enumerate(nova_cols):
        if column.shape != (n_48k,):
            raise ValueError(f"NovaSR returned shape {column.shape}, expected {n_48k} samples")
        if not column.any() and x_16k[:, ch].any():
            raise ValueError("NovaSR returned silence for a non-silent channel")
    nova_48k = np.stack(nova_cols, axis=1)

    eff_xover = float(min(crossover_hz, 0.45 * in_rate, 7900.0))
    eff_xover = max(1500.0, eff_xover)

    if band_merge and n_48k >= 64:
        padlen = min(24, n_48k - 1)
        sos_lp = butter(4, eff_xover, btype="lowpass", fs=48000.0, output="sos")
        sos_hp = butter(4, eff_xover, btype="highpass", fs=48000.0, output="sos")
        low = sosfiltfilt(sos_lp, base_48k, axis=0, padlen=padlen)
        high = sosfiltfilt(sos_hp, nova_48k, axis=0, padlen=padlen)
        gain = float(10.0 ** (high_gain_db / 20.0))
        merged_48k = (low + gain * high).astype(np.float32)
    else:
        merged_48k = nova_48k

    in_hi_db = _highband_dbfs(base_48k)
    out_hi_db = _highband_dbfs(merged_48k)

    out = _resample_exact(merged_48k, 48000, out_rate, n_out)
    if not np.isfinite(out).all():
        raise ValueError("Non-finite audio samples after upscaling")

    ceiling = float(10.0 ** (peak_dbfs / 20.0))
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    if peak > ceiling and peak > 0:
        out = out * (ceiling / peak)
        peak = float(np.max(np.abs(out)))
    actual_peak_dbfs = round(20.0 * math.log10(max(peak, 1e-6)), 2)

    report = {
        "engine": "novasr",
        "input_rate": int(in_rate),
        "sample_rate": int(out_rate),
        "channels": int(channels),
        "input_frames": int(len(samples)),
        "output_frames": int(len(out)),
        "duration_seconds": round(len(out) / float(out_rate), 4),
        "band_merge": bool(band_merge),
        "effective_crossover_hz": round(eff_xover, 1),
        "high_gain_db": round(float(high_gain_db), 2),
        "input_highband_dbfs": in_hi_db,
        "output_highband_dbfs": out_hi_db,
        "highband_gain_db": round(out_hi_db - in_hi_db, 2),
        "peak_dbfs": actual_peak_dbfs,
        "clean_clock": True,
    }
    return out, report


def run(step: dict, dest: Path, resolve, render) -> Path:
    src = Path(resolve(step["input"]))
    samples, in_rate = _read_audio(src)
    sd = load_novasr_safetensors(find_weights(), expected_sha256=NOVASR_SHA256)
    out_rate = int(step.get("sample_rate", 48000))
    out, report = upscale_audio(
        samples,
        in_rate,
        sd,
        out_rate=out_rate,
        band_merge=bool(step.get("band_merge", True)),
        crossover_hz=float(step.get("crossover_hz", 7400.0)),
        high_gain_db=float(step.get("high_gain_db", 0.0)),
        peak_dbfs=float(step.get("peak_dbfs", -1.0)),
    )
    pcm16 = np.clip(np.rint(out * 32768.0), -32767, 32767).astype("<i2")
    out_wav = dest / "upscaled.wav"
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(pcm16.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(out_rate)
        wf.writeframes(pcm16.tobytes())
    (dest / "audioupscale.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out_wav


def measure(step: dict, path: Path) -> dict:
    return json.loads((path.parent / "audioupscale.json").read_text(encoding="utf-8"))

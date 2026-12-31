"""Native 48 kHz speech enhancement using DeepFilterNet3 ONNX (MIT/Apache-2.0)."""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np

SAMPLE_RATE = 48000
FFT_SIZE = 960
HOP_SIZE = 480
FREQ_BINS = FFT_SIZE // 2 + 1  # 481
ERB_BANDS = 32
DF_BINS = 96
DF_ORDER = 5
DF_LOOKAHEAD = 2
NORM_ALPHA = 0.99
AUX_FLOATS = FREQ_BINS * ERB_BANDS + ERB_BANDS * FREQ_BINS + FFT_SIZE


def load_auxiliary(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load forward ERB [481,32], inverse ERB [32,481], and Vorbis window [960]."""
    raw = np.fromfile(str(path), dtype="<f4")
    if raw.size != AUX_FLOATS:
        raise ValueError(
            f"Unexpected DeepFilterNet3 auxiliary size: {raw.size} floats (expected {AUX_FLOATS})"
        )
    n_erb = FREQ_BINS * ERB_BANDS
    erb_fb = raw[:n_erb].reshape(FREQ_BINS, ERB_BANDS).copy()
    erb_inv = raw[n_erb : 2 * n_erb].reshape(ERB_BANDS, FREQ_BINS).copy()
    window = raw[2 * n_erb :].copy()
    return erb_fb, erb_inv, window


def stft_analysis(samples: np.ndarray, window: np.ndarray) -> np.ndarray:
    """Streaming-equivalent libDF analysis STFT -> complex64 [T, 481]."""
    x = np.asarray(samples, dtype=np.float32)
    # Pad to a whole number of hop frames; prepend one hop of zeros to match libDF analysis_mem init.
    rem = len(x) % HOP_SIZE
    if rem:
        x = np.pad(x, (0, HOP_SIZE - rem))
    n_frames = len(x) // HOP_SIZE
    padded = np.concatenate([np.zeros(HOP_SIZE, dtype=np.float32), x])
    # Frame t uses padded[t*HOP : t*HOP + FFT_SIZE]
    stride = padded.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        padded, shape=(n_frames, FFT_SIZE), strides=(HOP_SIZE * stride, stride)
    )
    wnorm = np.float32(1.0 / FFT_SIZE)
    spec = np.fft.rfft(frames * window[None, :], n=FFT_SIZE, axis=-1) * wnorm
    return spec.astype(np.complex64)


def istft_synthesis(spec: np.ndarray, window: np.ndarray) -> np.ndarray:
    """Streaming-equivalent libDF synthesis ISTFT -> float32 [T * 480]."""
    n_frames = spec.shape[0]
    # NumPy irfft divides by FFT_SIZE, whereas libDF realfft inverse does not.
    frames = np.fft.irfft(spec, n=FFT_SIZE, axis=-1).astype(np.float32) * (
        np.float32(FFT_SIZE) * window[None, :]
    )
    out = np.zeros(n_frames * HOP_SIZE + HOP_SIZE, dtype=np.float32)
    # Overlap-add: frames[:, :480] + previous frames[:, 480:]
    for t in range(n_frames):
        s = t * HOP_SIZE
        out[s : s + FFT_SIZE] += frames[t]
    return out[: n_frames * HOP_SIZE]


def compute_features(
    spec: np.ndarray, erb_fb: np.ndarray, alpha: float = NORM_ALPHA
) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized feat_erb [1,1,T,32] and feat_spec [1,2,T,96] matching libDF."""
    n_frames = spec.shape[0]
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
    erb_db = 10.0 * np.log10(power @ erb_fb + np.float32(1e-10))

    mean_state = np.linspace(-60.0, -90.0, ERB_BANDS, dtype=np.float32)
    feat_erb = np.empty((n_frames, ERB_BANDS), dtype=np.float32)
    one_minus_a = np.float32(1.0 - alpha)
    a32 = np.float32(alpha)
    for t in range(n_frames):
        row = erb_db[t]
        mean_state = row * one_minus_a + mean_state * a32
        feat_erb[t] = (row - mean_state) / np.float32(40.0)

    df_spec = spec[:, :DF_BINS]
    mag = np.abs(df_spec).astype(np.float32)
    unit_state = np.linspace(0.001, 0.0001, DF_BINS, dtype=np.float32)
    feat_spec = np.empty((2, n_frames, DF_BINS), dtype=np.float32)
    for t in range(n_frames):
        unit_state = mag[t] * one_minus_a + unit_state * a32
        inv_sqrt = np.float32(1.0) / np.sqrt(unit_state)
        feat_spec[0, t] = df_spec[t].real * inv_sqrt
        feat_spec[1, t] = df_spec[t].imag * inv_sqrt

    return feat_erb[None, None, :, :], feat_spec[None, :, :, :]


def apply_deep_filter(
    spec: np.ndarray, erb_mask: np.ndarray, df_coefs: np.ndarray, erb_inv: np.ndarray
) -> np.ndarray:
    """Fuse ERB mask (bins >= 96) with order-5 complex deep filter (bins < 96)."""
    # erb_mask: [1, 1, T, 32], df_coefs: [1, 5, T, 96, 2]
    full_mask = erb_mask[0, 0] @ erb_inv  # [T, 481]
    enhanced = (spec * full_mask).astype(np.complex64)

    n_frames = spec.shape[0]
    pad_left = DF_ORDER - DF_LOOKAHEAD - 1  # 2
    pad_right = DF_LOOKAHEAD  # 2
    spec_df = np.pad(spec[:, :DF_BINS], ((pad_left, pad_right), (0, 0)))
    coefs_c = df_coefs[0, :, :, :, 0] + 1j * df_coefs[0, :, :, :, 1]  # [5, T, 96]

    filtered = np.zeros((n_frames, DF_BINS), dtype=np.complex64)
    for k in range(DF_ORDER):
        filtered += spec_df[k : k + n_frames] * coefs_c[k]
    enhanced[:, :DF_BINS] = filtered
    return enhanced


def enhance_channel(
    session,
    samples: np.ndarray,
    rate: int,
    erb_fb: np.ndarray,
    erb_inv: np.ndarray,
    window: np.ndarray,
    atten_lim_db: float | None = None,
) -> np.ndarray:
    """Enhance one 1D float channel at native 48 kHz and return at original rate/length."""
    from scipy import signal

    x = np.asarray(samples, dtype=np.float32)
    orig_len = len(x)
    if orig_len == 0:
        return x.copy()
    if rate != SAMPLE_RATE:
        g = math.gcd(SAMPLE_RATE, rate)
        x48 = signal.resample_poly(x, SAMPLE_RATE // g, rate // g).astype(np.float32)
    else:
        x48 = x
    len48 = len(x48)

    # Append 960-sample analysis tail, then strip 480-sample STFT algorithmic delay.
    padded = np.pad(x48, (0, FFT_SIZE))
    spec = stft_analysis(padded, window)
    feat_erb, feat_spec = compute_features(spec, erb_fb)
    erb_mask, df_coefs = session.run(
        ["erb_mask", "df_coefs"],
        {"feat_erb": feat_erb, "feat_spec": feat_spec},
    )
    spec_e = apply_deep_filter(spec, erb_mask, df_coefs, erb_inv)
    if atten_lim_db is not None and abs(atten_lim_db) > 0:
        lim = np.float32(10.0 ** (-abs(atten_lim_db) / 20.0))
        spec_e = spec * lim + spec_e * (np.float32(1.0) - lim)
    y48 = istft_synthesis(spec_e, window)
    delay = FFT_SIZE - HOP_SIZE  # 480
    y48 = y48[delay : delay + len48]
    if len(y48) < len48:
        y48 = np.pad(y48, (0, len48 - len(y48)))

    if rate != SAMPLE_RATE:
        g = math.gcd(SAMPLE_RATE, rate)
        y = signal.resample_poly(y48, rate // g, SAMPLE_RATE // g).astype(np.float64)
        if len(y) < orig_len:
            y = np.pad(y, (0, orig_len - len(y)))
        return y[:orig_len]
    return y48.astype(np.float64)

"""Report-only audio QA: technical levels, spectral/onset loop check, ASR WER, and CLAP prompt match."""
from __future__ import annotations

import contextlib
import gc
import json
import math
import os
from pathlib import Path
import re
import sys
import unicodedata

import wavcheck


REQUIRED = "input"
DEFAULTS = {
    "transcribe": False,
    "beats_per_bar": 4,
    "loop": False,
    "loop_window_ms": 500.0,
    "spectrogram": False,
    "device": "auto",
    "min_lufs": -35.0,
    "max_lufs": -6.0,
    "max_true_peak_dbtp": -1.0,
    "max_clipped_samples": 0,
    "silence_threshold_dbfs": -60.0,
    "max_silence_ratio": 0.5,
    "max_tempo_drift_ms": 5.0,
    "max_loop_jump": 0.05,
    "max_loop_rms_diff_db": 3.0,
    "min_loop_spectral_similarity": 0.75,
    "max_loop_seam_flux_ratio": 2.5,
    "max_loop_onset_ratio": 2.5,
    "max_wer": 0.15,
    "min_clap": 0.20,
}
FIELDS = " ".join([
    "expected_frames", "expected_loop_samples", "expected_time_reference",
    "input",
    "text",
    "transcribe",
    "language",
    "prompt",
    "bpm",
    "beats_per_bar",
    "loop",
    "loop_window_ms",
    "spectrogram",
    "device",
    "min_lufs",
    "max_lufs",
    "max_true_peak_dbtp",
    "max_clipped_samples",
    "silence_threshold_dbfs",
    "max_silence_ratio",
    "max_tempo_drift_ms",
    "max_loop_jump",
    "max_loop_rms_diff_db",
    "min_loop_spectral_similarity",
    "max_loop_seam_flux_ratio",
    "max_loop_onset_ratio",
    "max_wer",
    "min_clap",
])

_ALLOWED = set(FIELDS.split()) | {"id", "seed", "kind"}
_DEVICES = ("auto", "cpu", "cuda")
_WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*", re.UNICODE)


def _runtime_home() -> Path:
    import paths
    return paths.runtime_home


def _packages_dir() -> Path:
    return _runtime_home() / "packages/audioqa"


def _whisper_model_dir() -> Path:
    return _runtime_home() / "models/audioqa/faster-whisper-large-v3-turbo"


def _clap_model_dir() -> Path:
    return _runtime_home() / "models/audioqa/clap-general"


def _finite_number(val, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValueError(f"{name} must be a finite number")
    return float(val)


def _opt_number(job: dict, name: str, *, default, low: float | None = None, high: float | None = None,
                strict_low: bool = False, allow_none: bool = False) -> float | None:
    if name not in job:
        return default
    raw = job[name]
    if raw is None:
        if allow_none:
            return None
        raise ValueError(f"{name} must be a finite number")
    val = _finite_number(raw, name)
    if low is not None and (val <= low if strict_low else val < low):
        op = ">" if strict_low else ">="
        raise ValueError(f"{name} must be {op} {low}")
    if high is not None and val > high:
        raise ValueError(f"{name} must be <= {high}")
    return val


def _params(job: dict) -> dict:
    if not isinstance(job, dict):
        raise ValueError("audioqa job must be a JSON object")
    extras = set(job) - _ALLOWED
    if extras:
        raise ValueError(f"unsupported keys {sorted(extras)}")
    for key in ("input", "text", "prompt", "language"):
        if key in job and (not isinstance(job[key], str) or not job[key].strip()):
            raise ValueError(f"{key} must be a non-empty string")
    opts = dict(DEFAULTS)
    expected = {k.removeprefix("expected_"): v for k, v in job.items() if k.startswith("expected_")}
    for key in ("frames", "time_reference"):
        if key in expected and (type(expected[key]) != int or expected[key] < int(key == "frames")):
            raise ValueError(f"invalid expected_{key}")
    if "loop_samples" in expected:
        wavcheck.check_loop(expected["loop_samples"], expected.get("frames", 2**63))
    opts["expected"] = expected
    opts["text"] = job["text"].strip() if "text" in job else None
    opts["prompt"] = job["prompt"].strip() if "prompt" in job else None
    opts["language"] = job["language"].strip() if "language" in job else None

    for flag in ("transcribe", "loop", "spectrogram"):
        if flag in job:
            if type(job[flag]) is not bool:
                raise ValueError(f"{flag} must be boolean")
            opts[flag] = job[flag]

    if "device" in job:
        dev = job["device"]
        if not isinstance(dev, str) or dev not in _DEVICES:
            raise ValueError(f"device must be one of {list(_DEVICES)}")
        opts["device"] = dev

    opts["bpm"] = _opt_number(job, "bpm", default=None, low=0.0, high=1000.0, strict_low=True, allow_none=True)
    if "beats_per_bar" in job:
        bpb = job["beats_per_bar"]
        if type(bpb) is not int or not 1 <= bpb <= 32:
            raise ValueError("beats_per_bar must be an integer in 1..32")
        opts["beats_per_bar"] = bpb

    if "max_clipped_samples" in job:
        mc = job["max_clipped_samples"]
        if type(mc) is not int or mc < 0:
            raise ValueError("max_clipped_samples must be a non-negative integer")
        opts["max_clipped_samples"] = mc

    opts["loop_window_ms"] = _opt_number(job, "loop_window_ms", default=DEFAULTS["loop_window_ms"], low=50.0, high=2000.0)
    opts["min_lufs"] = _opt_number(job, "min_lufs", default=DEFAULTS["min_lufs"], low=-120.0, high=0.0, allow_none=True)
    opts["max_lufs"] = _opt_number(job, "max_lufs", default=DEFAULTS["max_lufs"], low=-120.0, high=0.0, allow_none=True)
    if opts["min_lufs"] is not None and opts["max_lufs"] is not None and opts["min_lufs"] > opts["max_lufs"]:
        raise ValueError("min_lufs must be <= max_lufs")
    opts["max_true_peak_dbtp"] = _opt_number(job, "max_true_peak_dbtp", default=DEFAULTS["max_true_peak_dbtp"], low=-60.0, high=6.0, allow_none=True)
    opts["silence_threshold_dbfs"] = _opt_number(job, "silence_threshold_dbfs", default=DEFAULTS["silence_threshold_dbfs"], low=-120.0, high=0.0)
    opts["max_silence_ratio"] = _opt_number(job, "max_silence_ratio", default=DEFAULTS["max_silence_ratio"], low=0.0, high=1.0, allow_none=True)
    opts["max_tempo_drift_ms"] = _opt_number(job, "max_tempo_drift_ms", default=DEFAULTS["max_tempo_drift_ms"], low=0.0, strict_low=True)
    opts["max_loop_jump"] = _opt_number(job, "max_loop_jump", default=DEFAULTS["max_loop_jump"], low=0.0, high=2.0, strict_low=True)
    opts["max_loop_rms_diff_db"] = _opt_number(job, "max_loop_rms_diff_db", default=DEFAULTS["max_loop_rms_diff_db"], low=0.0, strict_low=True)
    opts["min_loop_spectral_similarity"] = _opt_number(job, "min_loop_spectral_similarity", default=DEFAULTS["min_loop_spectral_similarity"], low=-1.0, high=1.0)
    opts["max_loop_seam_flux_ratio"] = _opt_number(job, "max_loop_seam_flux_ratio", default=DEFAULTS["max_loop_seam_flux_ratio"], low=0.0, strict_low=True)
    opts["max_loop_onset_ratio"] = _opt_number(job, "max_loop_onset_ratio", default=DEFAULTS["max_loop_onset_ratio"], low=0.0, strict_low=True)
    opts["max_wer"] = _opt_number(job, "max_wer", default=DEFAULTS["max_wer"], low=0.0, allow_none=True)
    opts["min_clap"] = _opt_number(job, "min_clap", default=DEFAULTS["min_clap"], low=-1.0, high=1.0, allow_none=True)
    return opts


def validate(job: dict) -> None:
    """Lightweight preflight parameter validation (paths checked by core)."""
    _params(job)


def _dbfs(linear: float) -> float | None:
    return round(20.0 * math.log10(linear), 2) if linear > 0.0 else None


def _k_weighting_filters(sample_rate: int):
    """Return ITU-R BS.1770-4 K-weighting (pre-filter shelf + RLB high-pass) biquads."""
    import numpy as np

    fs = float(sample_rate)
    filters = []
    # Stage 1: +4 dB high-shelf pre-filter (f0 = 1681.974 Hz). Skip only if Nyquist is below f0.
    f0_shelf = 1681.974450955533
    if fs > 2.0 * f0_shelf * 1.05:
        gain_db = 3.999843853973347
        q_shelf = 0.7071752369554196
        k = math.tan(math.pi * f0_shelf / fs)
        vh = 10.0 ** (gain_db / 20.0)
        vb = vh ** 0.4996667741545416
        a0 = 1.0 + k / q_shelf + k * k
        b = np.array([(vh + vb * k / q_shelf + k * k) / a0,
                      2.0 * (k * k - vh) / a0,
                      (vh - vb * k / q_shelf + k * k) / a0], dtype=np.float64)
        a = np.array([1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q_shelf + k * k) / a0], dtype=np.float64)
        filters.append((b, a))

    # Stage 2: RLB high-pass filter (f0 = 38.135 Hz).
    f0_hp = 38.13547087602444
    if fs > 2.0 * f0_hp * 1.05:
        q_hp = 0.5003270373238773
        k = math.tan(math.pi * f0_hp / fs)
        a0 = 1.0 + k / q_hp + k * k
        b = np.array([1.0 / a0, -2.0 / a0, 1.0 / a0], dtype=np.float64)
        a = np.array([1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q_hp + k * k) / a0], dtype=np.float64)
        filters.append((b, a))
    return filters


def _apply_biquad(y, b, a):
    """Apply a causal 2nd-order IIR filter to (frames, channels) using pure NumPy."""
    import numpy as np

    n = y.shape[0]
    r = math.sqrt(max(0.0, abs(float(a[2]))))
    ir_len = min(16384, max(512, int(math.ceil(-14.0 / math.log(r))) if 0.0 < r < 0.9999 else 512))
    ir_len = min(ir_len, n + 64)
    b0, b1, b2 = float(b[0]), float(b[1]), float(b[2])
    a1, a2 = float(a[1]), float(a[2])
    h = np.empty(ir_len, dtype=np.float64)
    y1 = y2 = 0.0
    for k in range(ir_len):
        x0 = 1.0 if k == 0 else 0.0
        x1 = 1.0 if k == 1 else 0.0
        x2 = 1.0 if k == 2 else 0.0
        val = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        h[k] = val
        y2, y1 = y1, val
    fft_n = 1 << int(math.ceil(math.log2(max(2, n + ir_len - 1))))
    hf = np.fft.rfft(h, n=fft_n)[:, None]
    yf = np.fft.rfft(y, n=fft_n, axis=0)
    return np.fft.irfft(yf * hf, n=fft_n, axis=0)[:n]


def _stft_mag(mono, n_fft: int, hop: int):
    """Compute magnitude STFT (freq_bins, frames) with Hann window using pure NumPy."""
    import numpy as np
    from numpy.lib.stride_tricks import sliding_window_view

    x = np.asarray(mono, dtype=np.float64)
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    frames = sliding_window_view(x, n_fft)[::hop]
    win = np.hanning(n_fft)
    scale = max(float(np.sum(win)), 1e-12)
    spec = np.fft.rfft(frames * win[None, :], axis=1) / scale
    return np.abs(spec).T


def measure_loudness(samples, sample_rate: int) -> dict:
    """Measure ITU-R BS.1770-4 integrated, momentary-max (400 ms) and short-term-max (3 s) LUFS."""
    import numpy as np

    y = np.asarray(samples, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    for b, a in _k_weighting_filters(sample_rate):
        y = _apply_biquad(y, b, a)

    # Channel power summed across mono or L/R (both have BS.1770-4 weight G_i = 1.0).
    power = np.sum(y * y, axis=1)
    n = len(power)
    block_400 = max(1, int(round(0.4 * sample_rate)))
    hop_100 = max(1, int(round(0.1 * sample_rate)))

    def _window_means(win: int, hop: int) -> np.ndarray:
        if n <= win:
            return np.array([float(np.mean(power))], dtype=np.float64)
        csum = np.concatenate(([0.0], np.cumsum(power)))
        starts = np.arange(0, n - win + 1, hop)
        return (csum[starts + win] - csum[starts]) / float(win)

    z_blocks = _window_means(block_400, hop_100)
    positive = z_blocks > 0.0
    if not np.any(positive):
        return {"integrated_lufs": None, "momentary_max_lufs": None, "short_term_max_lufs": None}

    block_lufs = np.full_like(z_blocks, -np.inf)
    block_lufs[positive] = -0.691 + 10.0 * np.log10(z_blocks[positive])
    momentary_max = round(float(np.max(block_lufs)), 2)

    # Short-term loudness (3.0 s window, 100 ms hop; falls back to full clip if < 3 s).
    block_3s = max(1, int(round(3.0 * sample_rate)))
    z_short = _window_means(block_3s, hop_100)
    z_short_pos = z_short[z_short > 0.0]
    short_term_max = round(float(-0.691 + 10.0 * math.log10(float(np.max(z_short_pos)))), 2) if len(z_short_pos) else None

    # Absolute gate (-70 LUFS) then relative gate (-10 LU below ungated mean).
    abs_mask = block_lufs > -70.0
    if not np.any(abs_mask):
        return {"integrated_lufs": None, "momentary_max_lufs": momentary_max, "short_term_max_lufs": short_term_max}
    mean_abs = float(np.mean(z_blocks[abs_mask]))
    rel_thresh = -0.691 + 10.0 * math.log10(mean_abs) - 10.0
    rel_mask = abs_mask & (block_lufs > rel_thresh)
    if not np.any(rel_mask):
        return {"integrated_lufs": None, "momentary_max_lufs": momentary_max, "short_term_max_lufs": short_term_max}
    integrated = round(float(-0.691 + 10.0 * math.log10(float(np.mean(z_blocks[rel_mask])))), 2)
    return {"integrated_lufs": integrated, "momentary_max_lufs": momentary_max, "short_term_max_lufs": short_term_max}


def measure_true_peak(samples) -> tuple[float, float | None]:
    """Estimate intersample true peak via 4x polyphase Kaiser-sinc FIR oversampling (ITU-R BS.1770-4)."""
    import numpy as np

    y = np.asarray(samples, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    sample_peak = float(np.max(np.abs(y)))
    if sample_peak == 0.0:
        return 0.0, None
    # 48-tap 4x polyphase windowed-sinc FIR (12 taps per phase, beta=5.0 Kaiser window).
    half_taps = 6
    grid = np.arange(-half_taps, half_taps, dtype=np.float64)
    tp = sample_peak
    for phase in (0.25, 0.5, 0.75):
        t = grid + phase
        kernel = np.sinc(t) * np.kaiser(len(t), 5.0)
        kernel /= float(np.sum(kernel))
        for ch in range(y.shape[1]):
            interp = np.convolve(y[:, ch], kernel, mode="same")
            peak_ch = float(np.max(np.abs(interp)))
            if peak_ch > tp:
                tp = peak_ch
    return round(tp, 6), _dbfs(tp)


def measure_silence(samples, sample_rate: int, threshold_dbfs: float = -60.0) -> dict:
    """Measure frame-level silence ratio and leading/trailing silence durations."""
    import numpy as np

    y = np.asarray(samples, dtype=np.float64)
    mono_sq = np.mean(y * y, axis=1) if y.ndim == 2 else y * y
    n = len(mono_sq)
    seconds = n / float(sample_rate)
    win = max(1, min(n, int(round(0.02 * sample_rate))))
    hop = max(1, win // 2)
    thresh_sq = (10.0 ** (threshold_dbfs / 20.0)) ** 2

    if n <= win:
        active = bool(float(np.mean(mono_sq)) >= thresh_sq)
        return {
            "silence_ratio": 0.0 if active else 1.0,
            "active_seconds": round(seconds if active else 0.0, 4),
            "leading_silence_s": 0.0 if active else round(seconds, 4),
            "trailing_silence_s": 0.0 if active else round(seconds, 4),
        }

    csum = np.concatenate(([0.0], np.cumsum(mono_sq)))
    starts = np.arange(0, n - win + 1, hop)
    frame_pow = (csum[starts + win] - csum[starts]) / float(win)
    active_mask = frame_pow >= thresh_sq
    active_idx = np.flatnonzero(active_mask)
    silence_ratio = round(float(1.0 - np.mean(active_mask)), 4)

    if len(active_idx) == 0:
        return {
            "silence_ratio": 1.0,
            "active_seconds": 0.0,
            "leading_silence_s": round(seconds, 4),
            "trailing_silence_s": round(seconds, 4),
        }

    first_sample = int(starts[active_idx[0]])
    last_sample = int(min(n, starts[active_idx[-1]] + win))
    leading = first_sample / float(sample_rate)
    trailing = max(0.0, (n - last_sample) / float(sample_rate))
    active_s = float(np.mean(active_mask)) * seconds
    return {
        "silence_ratio": silence_ratio,
        "active_seconds": round(active_s, 4),
        "leading_silence_s": round(leading, 4),
        "trailing_silence_s": round(trailing, 4),
    }


def analyze_technical(pcm, sample_rate: int, opts: dict) -> tuple[dict, list[str]]:
    """Run wavcheck plus ITU-R BS.1770-4 loudness, true peak, and silence checks."""
    import numpy as np

    bits = 16 if pcm.dtype == np.int16 else "float32"
    base = wavcheck.analyze_pcm(pcm, sample_rate, bits=bits, bpm=opts["bpm"], beats_per_bar=opts["beats_per_bar"], loop=False)
    samples = pcm.astype(np.float64) / (32768.0 if pcm.dtype == np.int16 else 1)
    loud = measure_loudness(samples, sample_rate)
    tp_lin, tp_dbtp = measure_true_peak(samples)
    sil = measure_silence(samples, sample_rate, threshold_dbfs=opts["silence_threshold_dbfs"])

    warnings: list[str] = []
    if base["silent"]:
        warnings.append("audio is silent or near-silent")
    if base["clipped_samples"] > opts["max_clipped_samples"]:
        warnings.append(f"hard clipping ({base['clipped_samples']} samples > max_clipped_samples {opts['max_clipped_samples']})")
    tp_clip = opts["max_true_peak_dbtp"] is not None and tp_dbtp is not None and tp_dbtp > opts["max_true_peak_dbtp"]
    if tp_clip:
        warnings.append(f"true peak {tp_dbtp:.2f} dBTP exceeds {opts['max_true_peak_dbtp']:.2f} dBTP")

    lufs = loud["integrated_lufs"]
    if not base["silent"]:
        if opts["min_lufs"] is not None and (lufs is None or lufs < opts["min_lufs"]):
            warnings.append(f"integrated loudness {lufs} LUFS below min_lufs {opts['min_lufs']:.2f}")
        if opts["max_lufs"] is not None and lufs is not None and lufs > opts["max_lufs"]:
            warnings.append(f"integrated loudness {lufs:.2f} LUFS exceeds max_lufs {opts['max_lufs']:.2f}")
    if opts["max_silence_ratio"] is not None and sil["silence_ratio"] > opts["max_silence_ratio"]:
        warnings.append(f"silence ratio {sil['silence_ratio']:.3f} exceeds max_silence_ratio {opts['max_silence_ratio']:.3f}")

    mono_info = base["mono_downmix"]
    if mono_info and mono_info["cancellation_risk"] in ("moderate", "high"):
        warnings.append(f"{mono_info['cancellation_risk']} mono downmix cancellation risk")

    tempo_info = base["tempo_grid"]
    if tempo_info is not None:
        tempo_info = dict(tempo_info)
        on_grid = abs(tempo_info["drift_ms"]) <= opts["max_tempo_drift_ms"]
        tempo_info["on_grid"] = on_grid
        if not on_grid:
            warnings.append(f"tempo grid drift {tempo_info['drift_ms']:+.3f} ms exceeds {opts['max_tempo_drift_ms']:.3f} ms")

    report = {
        "integrity_ok": base["integrity_ok"],
        "channels": base["channels"],
        "sample_rate": base["sample_rate"],
        "frames": base["frames"],
        "seconds": base["seconds"],
        "peak": base["peak"],
        **wavcheck.pcm_health(pcm, bits),
        "peak_dbfs": base["peak_dbfs"],
        "true_peak": tp_lin,
        "true_peak_dbtp": tp_dbtp,
        "true_peak_clipping": tp_clip,
        "rms": base["rms"],
        "rms_dbfs": base["rms_dbfs"],
        "integrated_lufs": lufs,
        "short_term_max_lufs": loud["short_term_max_lufs"],
        "momentary_max_lufs": loud["momentary_max_lufs"],
        "silent": base["silent"],
        "silence_ratio": sil["silence_ratio"],
        "active_seconds": sil["active_seconds"],
        "leading_silence_s": sil["leading_silence_s"],
        "trailing_silence_s": sil["trailing_silence_s"],
        "hard_clipping": base["hard_clipping"],
        "clipped_samples": base["clipped_samples"],
        "mono_downmix": mono_info,
        "tempo_grid": tempo_info,
    }
    return report, warnings


def analyze_loop(pcm, sample_rate: int, opts: dict) -> tuple[dict, list[str]]:
    """Extend wavcheck's loop seam jump with spectral and onset continuity across the wrap."""
    import numpy as np

    base_loop = wavcheck.analyze_pcm(pcm, sample_rate, bits=16 if pcm.dtype == np.int16 else "float32", loop=True)["loop"]
    samples = pcm.astype(np.float64) / (32768.0 if pcm.dtype == np.int16 else 1)
    mono = np.mean(samples, axis=1)
    n = len(mono)

    win_s = min(opts["loop_window_ms"] / 1000.0, (n / float(sample_rate)) / 2.0)
    win_n = max(16, min(n // 2, int(round(win_s * sample_rate))))
    head = mono[:win_n]
    tail = mono[-win_n:]

    head_rms = float(np.sqrt(np.mean(head * head)))
    tail_rms = float(np.sqrt(np.mean(tail * tail)))
    head_rms_db = _dbfs(head_rms)
    tail_rms_db = _dbfs(tail_rms)
    if head_rms_db is not None and tail_rms_db is not None:
        rms_diff_db = round(abs(tail_rms_db - head_rms_db), 2)
    elif head_rms_db is None and tail_rms_db is None:
        rms_diff_db = 0.0
    else:
        rms_diff_db = 96.0

    # Spectral similarity between tail window and head window (dB power spectrum cosine similarity).
    nperseg_sim = max(16, min(2048, win_n))
    hop_sim = max(4, nperseg_sim // 4)
    p_head = np.mean(_stft_mag(head, nperseg_sim, hop_sim) ** 2, axis=1)
    p_tail = np.mean(_stft_mag(tail, nperseg_sim, hop_sim) ** 2, axis=1)
    peak_p = max(float(np.max(p_head)), float(np.max(p_tail)))
    if peak_p <= 1e-18:
        spec_sim = 1.0
    else:
        floor_db = -80.0
        s_head = np.maximum(floor_db, 10.0 * np.log10(np.maximum(p_head / peak_p, 1e-18))) - floor_db
        s_tail = np.maximum(floor_db, 10.0 * np.log10(np.maximum(p_tail / peak_p, 1e-18))) - floor_db
        denom = float(np.linalg.norm(s_head) * np.linalg.norm(s_tail))
        spec_sim = float(np.dot(s_head, s_tail) / denom) if denom > 0.0 else 0.0
    spec_sim = round(max(-1.0, min(1.0, spec_sim)), 4)

    # Frame-level STFT for spectral flux and onset strength across interior and wrap seam.
    target_fft = 1 << max(6, min(10, int(round(math.log2(max(64.0, sample_rate * 0.022))))))
    n_fft = max(16, min(target_fft, n // 4 if n >= 64 else n))
    hop = max(4, n_fft // 4)
    log_mag = np.log1p(100.0 * _stft_mag(mono, n_fft, hop))

    if log_mag.shape[1] >= 2:
        diff_all = np.diff(log_mag, axis=1)
        interior_flux = np.linalg.norm(diff_all, axis=0)
        interior_onset = np.mean(np.maximum(0.0, diff_all), axis=0)
        med_flux = float(np.median(interior_flux))
        p95_onset = float(np.percentile(interior_onset, 95))
    else:
        interior_onset = np.zeros(1, dtype=np.float64)
        med_flux = 0.0
        p95_onset = 0.0

    # Build a short slice straddling the exact wrap (tail_pad + head_pad) and inspect transitions across the seam.
    pad = max(n_fft * 2, min(win_n, n // 2))
    seam_sig = np.concatenate((mono[-pad:], mono[:pad]))
    log_seam = np.log1p(100.0 * _stft_mag(seam_sig, n_fft, hop))
    if log_seam.shape[1] >= 2:
        seam_diff = np.diff(log_seam, axis=1)
        seam_flux_arr = np.linalg.norm(seam_diff, axis=0)
        seam_onset_arr = np.mean(np.maximum(0.0, seam_diff), axis=0)
        # Transition index j compares frame j (centered at j*hop + n_fft/2) to frame j+1.
        # Frames touching the wrap index `pad` have centers within [pad - n_fft/2, pad + n_fft/2].
        centers = np.arange(log_seam.shape[1]) * hop + (n_fft / 2.0)
        mid_idx = np.flatnonzero((centers[:-1] <= pad + hop) & (centers[1:] >= pad - hop))
        if len(mid_idx) == 0:
            mid_idx = np.array([len(seam_flux_arr) // 2])
        seam_flux = float(np.max(seam_flux_arr[mid_idx]))
        seam_onset = float(np.max(seam_onset_arr[mid_idx]))
    else:
        seam_flux = 0.0
        seam_onset = 0.0

    if seam_flux <= 1e-3 and med_flux <= 1e-3:
        seam_flux_ratio = 1.0
    else:
        seam_flux_ratio = seam_flux / max(med_flux, 1e-4)

    if seam_onset <= 1e-4 and p95_onset <= 1e-4:
        seam_onset_ratio = 1.0
    else:
        seam_onset_ratio = seam_onset / max(p95_onset, 1e-4)

    # Compare onset energy in the head window vs tail window (catches crossfade-suppressed downbeats).
    win_frames = max(1, int(round((win_n - n_fft) / hop)) + 1)
    if len(interior_onset) >= 2:
        k_frames = max(1, min(win_frames, len(interior_onset) // 2))
        head_onset = float(np.mean(interior_onset[:k_frames]))
        tail_onset = float(np.mean(interior_onset[-k_frames:]))
    else:
        head_onset = tail_onset = float(np.mean(interior_onset))

    if max(head_onset, tail_onset) <= 1e-4:
        head_tail_onset_ratio = 1.0
    else:
        head_tail_onset_ratio = max(head_onset, tail_onset) / max(min(head_onset, tail_onset), 1e-4)

    seam_flux_ratio = round(seam_flux_ratio, 3)
    seam_onset_ratio = round(seam_onset_ratio, 3)
    head_tail_onset_ratio = round(head_tail_onset_ratio, 3)

    click_risk = base_loop["boundary_jump"] >= opts["max_loop_jump"]
    warnings: list[str] = []
    if click_risk:
        warnings.append(
            f"loop boundary jump {base_loop['boundary_jump']:.4f} ({base_loop['boundary_jump_pcm']} PCM) "
            f">= max_loop_jump {opts['max_loop_jump']:.4f}"
        )
    if rms_diff_db > opts["max_loop_rms_diff_db"]:
        warnings.append(
            f"loop head/tail RMS imbalance {rms_diff_db:.2f} dB "
            f"(head {head_rms_db} vs tail {tail_rms_db} dBFS) > {opts['max_loop_rms_diff_db']:.2f} dB"
        )
    if spec_sim < opts["min_loop_spectral_similarity"]:
        warnings.append(
            f"loop spectral similarity {spec_sim:.4f} < min_loop_spectral_similarity {opts['min_loop_spectral_similarity']:.4f}"
        )
    if seam_flux_ratio > opts["max_loop_seam_flux_ratio"]:
        warnings.append(
            f"loop seam spectral flux ratio {seam_flux_ratio:.3f} > max_loop_seam_flux_ratio {opts['max_loop_seam_flux_ratio']:.3f}"
        )
    if seam_onset_ratio > opts["max_loop_onset_ratio"]:
        warnings.append(
            f"loop seam onset ratio {seam_onset_ratio:.3f} > max_loop_onset_ratio {opts['max_loop_onset_ratio']:.3f}"
        )
    if head_tail_onset_ratio > opts["max_loop_onset_ratio"]:
        warnings.append(
            f"loop head/tail onset imbalance {head_tail_onset_ratio:.3f} > max_loop_onset_ratio {opts['max_loop_onset_ratio']:.3f}"
        )

    report = {
        "boundary_jump": base_loop["boundary_jump"],
        "boundary_jump_pcm": base_loop["boundary_jump_pcm"],
        "boundary_jump_dbfs": base_loop["boundary_jump_dbfs"],
        "click_risk": click_risk,
        "window_ms": round(win_n * 1000.0 / sample_rate, 1),
        "head_rms_dbfs": head_rms_db,
        "tail_rms_dbfs": tail_rms_db,
        "tail_head_rms_diff_db": rms_diff_db,
        "spectral_similarity": spec_sim,
        "seam_spectral_flux_ratio": seam_flux_ratio,
        "seam_onset_ratio": seam_onset_ratio,
        "head_onset_mean": round(head_onset, 5),
        "tail_onset_mean": round(tail_onset, 5),
        "head_tail_onset_ratio": head_tail_onset_ratio,
        "passed": not warnings,
    }
    return report, warnings


_VULGAR_FRACTIONS = {
    "\u00bc": " quarter ",
    "\u00bd": " half ",
    "\u00be": " three quarters ",
    "\u2153": " third ",
    "\u2154": " two thirds ",
}


def _collapse_fraction_articles(words: list[str]) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(words):
        if i + 1 < len(words) and words[i] in ("a", "one") and words[i + 1] in ("quarter", "half", "third"):
            out.append(words[i + 1])
            i += 2
        else:
            out.append(words[i])
            i += 1
    return out


def normalize_words(text: str) -> list[str]:
    """Normalize text to lowercase word tokens (preserving internal apostrophes)."""
    for glyph, spoken in _VULGAR_FRACTIONS.items():
        if glyph in text:
            text = text.replace(glyph, spoken)
    norm = unicodedata.normalize("NFKC", text).replace("\u2019", "'").replace("\u2018", "'").lower()
    return _WORD_RE.findall(norm)


_UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}


def _join_numbers(words: list[str]) -> list[str]:
    """English number words and digits as one run of digits: "eleven forty", "11 40" and "1140" all give "1140"."""
    out: list[str] = []
    i = 0
    while i < len(words):
        run, value, total = "", None, 0  # digits so far, the open number, its thousands
        while i < len(words):
            w, after = words[i], words[i + 1] if i + 1 < len(words) else ""
            small = _UNITS.get(w, _TENS.get(w))
            if w == "a" and after in ("hundred", "thousand") and value is None:
                value = 1
            elif w == "hundred" and value and value < 100:
                value *= 100
            elif w == "thousand" and value and not total:
                value, total = 0, value * 1000
            elif w == "and" and (after in _UNITS or after in _TENS) and (total or value) and (total + value) % 100 == 0:
                pass
            elif small is not None or w.isdecimal():
                room = small is not None and value is not None and (
                    small < 10 and value % 100 in range(20, 100, 10) and small
                    or value % 100 == 0 and (value or total) and small)
                if room:
                    value += small
                else:
                    if value is not None:
                        run, total = run + str(total + value), 0
                    value = small
                    if small is None:
                        run += w
            else:
                break
            i += 1
        if value is not None:
            run += str(total + value)
        if run:
            out.append(run)
        else:
            out.append(words[i])
            i += 1
    return out


def compute_wer(reference: str, hypothesis: str) -> dict:
    """Compute word error rate (WER) and word-level diff via Levenshtein alignment."""
    has_vulgar = any(g in reference or g in hypothesis for g in _VULGAR_FRACTIONS)
    ref = normalize_words(reference)
    hyp = normalize_words(hypothesis)
    if has_vulgar:
        ref = _collapse_fraction_articles(ref)
        hyp = _collapse_fraction_articles(hyp)
    if any(w.isdecimal() for w in ref + hyp):  # a transcript may write in digits what the text spells out
        ref, hyp = _join_numbers(ref), _join_numbers(hyp)
    n, m = len(ref), len(hyp)

    # DP table: dp[i][j] = (cost, op) where op in ('H', 'S', 'D', 'I')
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    ops = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
        ops[i][0] = "D"
    for j in range(1, m + 1):
        dp[0][j] = j
        ops[0][j] = "I"

    for i in range(1, n + 1):
        r = ref[i - 1]
        for j in range(1, m + 1):
            if r == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                ops[i][j] = "H"
            else:
                sub = dp[i - 1][j - 1] + 1
                dele = dp[i - 1][j] + 1
                ins = dp[i][j - 1] + 1
                best = min(sub, dele, ins)
                dp[i][j] = best
                ops[i][j] = "S" if best == sub else ("D" if best == dele else "I")

    i, j = n, m
    hits = subs = dels = ins_c = 0
    missing: list[str] = []
    extra: list[str] = []
    sub_detail: list[dict] = []
    while i > 0 or j > 0:
        op = ops[i][j]
        if op == "H":
            hits += 1
            i -= 1
            j -= 1
        elif op == "S":
            subs += 1
            sub_detail.append({"expected": ref[i - 1], "heard": hyp[j - 1]})
            i -= 1
            j -= 1
        elif op == "D":
            dels += 1
            missing.append(ref[i - 1])
            i -= 1
        else:
            ins_c += 1
            extra.append(hyp[j - 1])
            j -= 1

    missing.reverse()
    extra.reverse()
    sub_detail.reverse()
    wer = (subs + dels + ins_c) / float(n) if n > 0 else (0.0 if m == 0 else 1.0)
    return {
        "wer": round(wer, 4),
        "ref_word_count": n,
        "hyp_word_count": m,
        "hits": hits,
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins_c,
        "missing_words": missing,
        "extra_words": extra,
        "substitutions_detail": sub_detail,
    }


def _ensure_audioqa_packages() -> None:
    pkg = _packages_dir()
    if pkg.is_dir():
        s = str(pkg)
        if s not in sys.path:
            sys.path.insert(0, s)


def _resolve_cuda_target(device: str, min_free_gib: float) -> tuple[str, int]:
    """Validate and resolve the target CUDA ordinal and required free VRAM without silent CPU fallback."""
    import torch
    import host_info
    import setup_settings

    raw_cnt = torch.cuda.device_count() if (torch.cuda.is_available() and hasattr(torch.cuda, "device_count")) else (1 if torch.cuda.is_available() else 0)
    cuda_cnt = raw_cnt if isinstance(raw_cnt, int) else (1 if torch.cuda.is_available() else 0)
    dev_str, ordinal = host_info.resolve_runtime_device(
        device,
        cuda_count=cuda_cnt,
        configured=setup_settings.configured_gpu_device(),
        gpu_required=True,
    )
    idx = ordinal or 0
    free_bytes, _ = torch.cuda.mem_get_info() if idx == 0 else torch.cuda.mem_get_info(idx)
    need_mib = int(round(min_free_gib * 1024))
    free_mib = int(free_bytes) // 2**20
    if free_mib < need_mib:
        raise RuntimeError(
            f"audioqa on {dev_str} requires {need_mib} MiB free VRAM ({free_mib} MiB free); "
            "pass device='cpu' or free GPU memory."
        )
    return dev_str, idx


def _resample_mono_f32(samples, orig_sr: int, target_sr: int):
    """Resample mono or stereo audio to 1D float32 at target_sr using pure-NumPy FFT resampling."""
    import numpy as np

    y = np.asarray(samples, dtype=np.float64)
    mono = np.mean(y, axis=1) if y.ndim == 2 else y
    n = len(mono)
    if n == 0 or orig_sr == target_sr:
        return mono.astype(np.float32, copy=False)
    new_n = max(1, int(round(n * float(target_sr) / float(orig_sr))))
    spec = np.fft.rfft(mono)
    out_bins = new_n // 2 + 1
    out_spec = np.zeros(out_bins, dtype=np.complex128)
    copy_bins = min(len(spec), out_bins)
    out_spec[:copy_bins] = spec[:copy_bins]
    if new_n % 2 == 0 and copy_bins == out_bins and len(spec) > out_bins:
        # The new Nyquist bin represents both signs of the input frequency.
        out_spec[-1] *= 2
    if n % 2 == 0 and copy_bins == len(spec) and out_bins > len(spec):
        out_spec[len(spec) - 1] *= 0.5
    resampled = np.fft.irfft(out_spec, n=new_n) * (float(new_n) / float(n))
    return resampled.astype(np.float32)


def transcribe_audio(path: Path, *, language: str | None = None, device: str = "auto") -> dict:
    """Transcribe an audio file, see transcribe_samples."""
    pcm, sr, _ = _read(Path(path), {})
    return transcribe_samples(pcm, sr, language=language, device=device)


def transcribe_samples(pcm, sr: int, *, language: str | None = None, device: str = "auto") -> dict:
    """Transcribe speech locally with faster-whisper large-v3-turbo and per-word timestamps."""
    import numpy as np
    import capacity
    from render_lock import render_lock

    model_dir = _whisper_model_dir()
    if not (model_dir / "model.bin").is_file():
        raise FileNotFoundError(
            f"faster-whisper-large-v3-turbo weights missing at {model_dir}. "
            "Run ./art install --component faster-whisper-large-v3-turbo"
        )
    audio_16k = _resample_mono_f32(pcm.astype(np.float64) / (32768.0 if pcm.dtype == np.int16 else 1), sr, 16000)

    _ensure_audioqa_packages()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from faster_whisper import WhisperModel

    def _run_on(dev: str, ordinal: int = 0) -> dict:
        compute = "float16" if dev == "cuda" else "int8"
        threads = capacity.threads(8)
        extra_kw = {"device_index": ordinal} if (dev == "cuda" and ordinal) else {}
        model = WhisperModel(
            str(model_dir),
            device=dev,
            compute_type=compute,
            cpu_threads=threads,
            local_files_only=True,
            **extra_kw,
        )
        try:
            segments, info = model.transcribe(
                audio_16k,
                language=language,
                word_timestamps=True,
                beam_size=5,
                vad_filter=False,
            )
            texts = []
            words = []
            for seg in segments:
                if seg.text:
                    texts.append(seg.text.strip())
                for w in seg.words or ():
                    token = w.word.strip()
                    if not token:
                        continue
                    words.append({
                        "word": token,
                        "start": round(float(w.start), 3),
                        "end": round(float(w.end), 3),
                        "probability": round(float(w.probability), 4),
                    })
            return {
                "model": "faster-whisper-large-v3-turbo",
                "device": dev,
                "language": info.language,
                "language_probability": round(float(info.language_probability), 4),
                "transcript": " ".join(texts).strip(),
                "words": words,
            }
        finally:
            del model
            gc.collect()

    # Default runs int8 on CPU to avoid GPU contention; explicit cuda/cuda:N uses configured GPU with no silent fallback.
    if device == "cuda" or (isinstance(device, str) and device.startswith("cuda:")):
        with render_lock():
            import ctranslate2
            import host_info
            import setup_settings
            ct_count = ctranslate2.get_cuda_device_count()
            _, ordinal = host_info.resolve_runtime_device(
                device,
                cuda_count=ct_count,
                configured=setup_settings.configured_gpu_device(),
                gpu_required=True,
            )
            return _run_on("cuda", ordinal or 0)
    return _run_on("cpu")


def analyze_speech(path: Path, opts: dict, *, transcriber=None) -> tuple[dict, list[str]]:
    """Transcribe speech and optionally compare against reference text."""
    fn = transcriber or transcribe_audio
    result = dict(fn(path, language=opts["language"], device=opts["device"]))
    warnings: list[str] = []
    if opts["text"] is not None:
        diff = compute_wer(opts["text"], result.get("transcript", ""))
        result["reference"] = opts["text"]
        result.update(diff)
        passed = opts["max_wer"] is None or diff["wer"] <= opts["max_wer"]
        result["passed"] = passed
        if not passed:
            subs_fmt = [f"{s['expected']}->{s['heard']}" for s in diff["substitutions_detail"]]
            detail = f"missing={diff['missing_words']}, extra={diff['extra_words']}"
            if subs_fmt:
                detail += f", substituted={subs_fmt}"
            warnings.append(
                f"speech WER {diff['wer']:.4f} exceeds max_wer {opts['max_wer']:.4f} ({detail})"
            )
    else:
        result["passed"] = bool(result.get("transcript", "").strip())
        if not result["passed"]:
            warnings.append("speech transcription returned empty transcript")
    return result, warnings


def clap_embeddings(clips, texts, *, device: str = "auto") -> tuple[list, object, str]:
    """Offline LAION CLAP unit vectors: chunks x d per (samples, rate) clip, texts x d, and the device used."""
    import numpy as np
    import torch
    from transformers import ClapModel, ClapProcessor
    import capacity
    from render_lock import render_lock

    model_dir = _clap_model_dir()
    if not (model_dir / "pytorch_model.bin").is_file() and not (model_dir / "model.safetensors").is_file():
        raise FileNotFoundError(
            f"LAION CLAP weights missing at {model_dir}. Run ./art install --component clap-general"
        )

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        from transformers.utils import logging as hf_logging
        hf_logging.disable_progress_bar()
    except Exception:
        pass

    use_cuda = device == "cuda" or (isinstance(device, str) and device.startswith("cuda:"))
    with contextlib.ExitStack() as stack:
        if use_cuda:
            weight = model_dir / "model.safetensors"
            if not weight.is_file():
                weight = model_dir / "pytorch_model.bin"
            stack.enter_context(render_lock(vram_mib=2048, warm_weights=(weight,)))
            dev, _ = _resolve_cuda_target(device, min_free_gib=2.0)
        else:
            torch.set_num_threads(capacity.threads(8))
            dev = "cpu"

        processor = ClapProcessor.from_pretrained(str(model_dir), local_files_only=True)
        model = ClapModel.from_pretrained(str(model_dir), local_files_only=True).to(dev)
        model.eval()

        def unit(out):
            out = out.pooler_output if hasattr(out, "pooler_output") else out
            return (out / out.norm(dim=-1, keepdim=True).clamp_min(1e-12)).cpu().numpy()

        try:
            with torch.inference_mode():
                words = processor.tokenizer(list(texts), return_tensors="pt", padding=True)
                text_vectors = unit(model.get_text_features(**{k: v.to(dev) for k, v in words.items()}))
                clip_vectors = []
                for samples, rate in clips:
                    rows = []
                    for chunk in _clap_chunks(_resample_mono_f32(samples, rate, CLAP_RATE)):
                        heard = processor.feature_extractor([chunk], sampling_rate=CLAP_RATE, return_tensors="pt")
                        rows.append(unit(model.get_audio_features(**{k: v.to(dev) for k, v in heard.items()})))
                    clip_vectors.append(np.concatenate(rows))
        finally:
            del model, processor
            if use_cuda:
                torch.cuda.empty_cache()
            gc.collect()
    return clip_vectors, text_vectors, dev


CLAP_RATE = 48000


def _clap_chunks(mono):
    """Deterministic 10-second chunks, 5-second hop for clips over 10 s."""
    size, hop = 10 * CLAP_RATE, 5 * CLAP_RATE
    return [mono[pos:pos + size] for pos in range(0, max(1, len(mono) - size + hop), hop)]


def score_clap(samples, sample_rate: int, prompt: str, *, device: str = "auto") -> dict:
    """Compute deterministic LAION CLAP text-audio cosine similarity offline."""
    import numpy as np

    clips, text, dev = clap_embeddings([(samples, sample_rate)], [prompt], device=device)
    if len(clips) != 1:
        raise ValueError("Expected one CLAP result for the audio clip")
    heard = clips[0]
    if (heard.ndim != 2 or not len(heard) or text.shape != (1, heard.shape[1])
            or not np.isfinite(heard).all() or not np.isfinite(text).all()
            or not heard.any(axis=1).all() or not text.any()):
        raise ValueError("Invalid CLAP embeddings for the clip or prompt")
    mean = heard.mean(0)
    sim = float(mean @ text[0] / max(float(np.linalg.norm(mean)), 1e-12))
    return {
        "model": "laion/larger_clap_general",
        "device": dev,
        "prompt": prompt,
        "similarity": round(max(-1.0, min(1.0, sim)), 4),
        "chunks": len(heard),
    }


def analyze_prompt(samples, sample_rate: int, opts: dict, *, scorer=None) -> tuple[dict, list[str]]:
    """Run LAION CLAP text-audio similarity against the target prompt."""
    fn = scorer or score_clap
    result = dict(fn(samples, sample_rate, opts["prompt"], device=opts["device"]))
    warnings: list[str] = []
    passed = opts["min_clap"] is None or result["similarity"] >= opts["min_clap"]
    result["passed"] = passed
    if not passed:
        warnings.append(
            f"CLAP prompt similarity {result['similarity']:.4f} below min_clap {opts['min_clap']:.4f}"
        )
    return result, warnings


def _magma_lut():
    """256x3 perceptual magma-inspired RGB colormap without matplotlib."""
    import numpy as np

    stops = np.array([
        [0.00, 0, 0, 4],
        [0.25, 59, 15, 112],
        [0.50, 140, 41, 129],
        [0.75, 222, 73, 104],
        [0.90, 254, 159, 109],
        [1.00, 252, 253, 191],
    ], dtype=np.float64)
    x = np.linspace(0.0, 1.0, 256)
    rgb = np.stack([np.interp(x, stops[:, 0], stops[:, c]) for c in (1, 2, 3)], axis=1)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def write_spectrogram(samples, sample_rate: int, dest_path: Path) -> Path:
    """Render a compact log-magnitude STFT spectrogram PNG (0 Hz at bottom)."""
    import numpy as np
    from PIL import Image

    del sample_rate
    y = np.asarray(samples, dtype=np.float64)
    mono = np.mean(y, axis=1) if y.ndim == 2 else y
    n = len(mono)
    n_fft = max(64, min(2048, n))
    hop = max(16, n_fft // 4)
    mag = _stft_mag(mono, n_fft, hop)
    peak = float(np.max(mag))
    if peak <= 1e-12:
        norm = np.zeros_like(mag, dtype=np.float64)
    else:
        db = 20.0 * np.log10(np.maximum(mag / peak, 1e-5))
        norm = np.clip((db + 80.0) / 80.0, 0.0, 1.0)

    idx = np.clip(np.rint(norm * 255.0), 0, 255).astype(np.uint8)
    rgb = _magma_lut()[idx[::-1]]  # Flip so low frequencies are at the bottom.
    img = Image.fromarray(rgb, mode="RGB")
    target_h = 256
    target_w = max(640, min(1600, max(img.width, 640)))
    if img.size != (target_w, target_h):
        img = img.resize((target_w, target_h), Image.Resampling.BILINEAR)
    out = Path(dest_path)
    img.save(out, format="PNG")
    return out


def _read(path, expected):
    import audio_timing
    if path.suffix.lower() == ".wav" and not expected:
        try:
            pcm, rate, bits = wavcheck.read_pcm(path)
            if bits == 16:
                return pcm, rate, None
            return pcm.astype("float32") / (2**23), rate, None
        except ValueError as exc:
            if "unknown format" not in str(exc):
                raise
    pcm, timing = audio_timing.decode(path)
    return pcm, timing["sample_rate"], timing


def inspect_audio(
    path: Path,
    opts: dict,
    *,
    dest: Path | None = None,
    transcriber=None,
    clap_scorer=None,
) -> dict:
    """Inspect a delivery file and return the compact QA report dictionary."""
    import numpy as np

    src = Path(path)
    pcm, rate, timing = _read(src, opts.get("expected"))
    samples = pcm.astype(np.float64) / (32768.0 if pcm.dtype == np.int16 else 1)

    warnings: list[str] = []
    tech, tech_w = analyze_technical(pcm, rate, opts)
    warnings.extend(tech_w)
    if timing:
        import audio_timing
        warnings.extend(audio_timing.compare(timing, opts.get("expected", {})))
        tech["timing"] = timing

    loop_report = None
    if opts["loop"]:
        loop_report, loop_w = analyze_loop(pcm, rate, opts)
        warnings.extend(loop_w)

    speech_report = None
    if opts["text"] is not None or opts["transcribe"]:
        speech_report, speech_w = analyze_speech(src, opts, transcriber=transcriber)
        warnings.extend(speech_w)

    prompt_report = None
    if opts["prompt"] is not None:
        prompt_report, prompt_w = analyze_prompt(samples, rate, opts, scorer=clap_scorer)
        warnings.extend(prompt_w)

    spec_name = None
    if opts["spectrogram"]:
        if dest is None:
            raise ValueError("spectrogram=True requires a destination directory")
        spec_path = write_spectrogram(samples, rate, Path(dest) / "spectrogram.png")
        spec_name = spec_path.name

    thresholds = {
        "min_lufs": opts["min_lufs"],
        "max_lufs": opts["max_lufs"],
        "max_true_peak_dbtp": opts["max_true_peak_dbtp"],
        "max_clipped_samples": opts["max_clipped_samples"],
        "silence_threshold_dbfs": opts["silence_threshold_dbfs"],
        "max_silence_ratio": opts["max_silence_ratio"],
        "max_tempo_drift_ms": opts["max_tempo_drift_ms"],
    }
    if opts["loop"]:
        thresholds.update({
            "loop_window_ms": opts["loop_window_ms"],
            "max_loop_jump": opts["max_loop_jump"],
            "max_loop_rms_diff_db": opts["max_loop_rms_diff_db"],
            "min_loop_spectral_similarity": opts["min_loop_spectral_similarity"],
            "max_loop_seam_flux_ratio": opts["max_loop_seam_flux_ratio"],
            "max_loop_onset_ratio": opts["max_loop_onset_ratio"],
        })
    if opts["text"] is not None:
        thresholds["max_wer"] = opts["max_wer"]
    if opts["prompt"] is not None:
        thresholds["min_clap"] = opts["min_clap"]

    return {
        "ok": not warnings,
        "technical": tech,
        "loop": loop_report,
        "speech": speech_report,
        "prompt_adherence": prompt_report,
        "spectrogram": spec_name,
        "thresholds": thresholds,
        "warnings": warnings,
    }


def audioqa(job: dict, dest: Path, resolve, render) -> Path:
    """Step entrypoint: inspect WAV asset and write audioqa.json (plus optional spectrogram.png) in dest."""
    del render
    opts = _params(job)
    if not job.get("input"):
        raise ValueError("audioqa requires an input audio path")
    src = Path(resolve(job["input"]))
    dest_dir = Path(dest)
    report = inspect_audio(src, opts, dest=dest_dir)
    out = dest_dir / "audioqa.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return out

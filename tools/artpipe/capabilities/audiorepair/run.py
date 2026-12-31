"""Full-band CPU audio repair: declip, declick, hum notch, rumble cut and FFT denoise."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import wave

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt

import wavcheck


def _estimate_noise_floor_db(samples: np.ndarray, rate: int) -> float:
    win = max(64, int(round(rate * 0.020)))
    n = len(samples) // win
    if n < 2:
        rms = float(np.sqrt(np.mean(samples * samples))) if len(samples) else 1e-6
        return float(np.clip(20.0 * math.log10(max(rms, 1e-8)), -80.0, -20.0))
    blocks = samples[: n * win].reshape(n, win, samples.shape[1])
    power = np.mean(blocks * blocks, axis=(1, 2))
    rms = np.sqrt(np.maximum(power, 1e-16))
    db = 20.0 * np.log10(rms)
    # Use 10th percentile of active/non-zero blocks
    non_zero = db[db > -88.0]
    est = float(np.percentile(non_zero, 10.0)) if len(non_zero) else -70.0
    return float(np.clip(est, -80.0, -20.0))


def _high_band_rms(samples: np.ndarray, rate: int) -> float | None:
    if rate <= 17000 or len(samples) < 64:
        return None
    cutoff = min(8000.0, 0.45 * rate)
    sos = butter(4, cutoff, btype="highpass", fs=rate, output="sos")
    hi = sosfiltfilt(sos, samples, axis=0, padlen=min(24, len(samples) - 1))
    return float(np.sqrt(np.mean(hi * hi)))


def _ffmpeg_filter_f32(samples: np.ndarray, rate: int, af_chain: str, late: int = 0) -> np.ndarray:
    """The filtered samples, moved back by the `late` samples that the chain adds in front."""
    channels = samples.shape[1]
    n_frames = len(samples)
    # Pad tail slightly so overlap-add filters (adeclip/adeclick/afftdn) flush full length
    pad_n = min(max(2048, rate // 10), max(2048, n_frames))
    padded = np.pad(samples.astype(np.float32), ((0, pad_n), (0, 0)), mode="edge")
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error",
         "-f", "f32le", "-ar", str(rate), "-ac", str(channels), "-i", "pipe:0",
         "-af", af_chain,
         "-f", "f32le", "-ar", str(rate), "-ac", str(channels), "pipe:1"],
        input=padded.astype("<f4").tobytes(),
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg audiorepair filter failed: {proc.stderr.decode(errors='replace').strip()[-400:]}")
    out = np.frombuffer(proc.stdout, dtype="<f4").reshape(-1, channels)[late:].copy()
    if len(out) >= n_frames:
        return out[:n_frames].astype(np.float64)
    res = np.zeros((n_frames, channels), dtype=np.float64)
    res[: len(out)] = out
    return res


def _protected_harmonics(samples, rate, frequencies):
    """Look for strong program tones at notch centers before applying any filters."""
    if len(frequencies) <= 1:
        return []
    if len(samples) < 4 * rate / frequencies[0]:
        return [{"hz": freq, "reason": "too_short_to_distinguish"} for freq in frequencies[1:]]
    width = min(rate, len(samples))
    taper = np.hanning(width)
    phase = -2j * np.pi * np.outer(frequencies, np.arange(width) / rate)
    kernels = (2 / taper.sum()) * np.exp(phase) * taper
    protected = np.zeros(len(frequencies) - 1, dtype=bool)
    # Keep a tone that is about 6 dB above the fundamental in any one channel
    # and window. A full-take average could hide a short wanted note.
    for start in range(0, len(samples), width):
        part = samples[min(start, len(samples) - width):][:width]
        levels = np.abs(kernels @ part)
        protected |= np.any(levels[1:] >= np.maximum(2 * levels[:1], 10 ** (-50 / 20)), axis=1)
    return [{"hz": freq, "reason": "stronger_than_fundamental"} for freq, keep in zip(frequencies[1:], protected) if keep]


def run(step: dict, dest: Path, resolve, render) -> Path:
    del render
    speech = None
    if step.get("engine") == "deepfilternet3" and step.get("denoise_db", 12) > 0:
        from capabilities.isolate.run import denoiser
        speech = denoiser({"kind": "audiorepair", **step})
    src_path = Path(resolve(step["input"]))
    pcm_in, rate, bits = wavcheck.read_pcm(src_path)
    scale_in = float(1 << (bits - 1))
    dry = pcm_in.astype(np.float64) / scale_in
    n_frames, channels = dry.shape
    if n_frames < 32:
        raise ValueError("audiorepair requires at least 32 audio frames")

    before_qa = wavcheck.analyze_pcm(pcm_in, rate, bits=bits)
    before_dc = float(np.max(np.abs(np.mean(dry, axis=0))))
    before_floor = _estimate_noise_floor_db(dry, rate)
    before_hi = _high_band_rms(dry, rate)
    near_clip_in = int(np.sum(np.abs(dry) >= 0.995))

    # 1. Remove DC offset before plateau/spike detection
    work = dry - np.mean(dry, axis=0, keepdims=True)
    applied: list[str] = ["dc_remove"]

    # 2. Build float32 FFmpeg restoration filter chain (adeclip -> adeclick -> afftdn)
    filters: list[str] = []
    if step.get("declip", True) and near_clip_in > 0:
        filters.append("adeclip=w=55:o=75:a=8:t=5:n=1000")
        applied.append("declip")
    if step.get("declick", True):
        filters.append("adeclick=w=55:o=75:a=2:t=2.5")
        applied.append("declick")
    denoise_db = float(step.get("denoise_db", 12.0))
    engine = step.get("engine", "afftdn")
    floor_used = float(step["noise_floor_db"]) if step.get("noise_floor_db") is not None else before_floor
    floor_used = float(np.clip(floor_used, -80.0, -20.0))
    if denoise_db > 0 and engine == "afftdn":
        nr = float(np.clip(denoise_db, 0.01, 97.0))
        filters.append(f"afftdn=nr={nr:.2f}:nf={floor_used:.2f}:tn=1")
        applied.append("denoise")

    if filters:
        # afftdn gives its result 25 ms late and does not say so.
        work = _ffmpeg_filter_f32(work, rate, ",".join(filters), rate // 40 if "denoise" in applied else 0)

    if speech:
        limit = denoise_db if denoise_db < 48 else None
        work = np.stack([speech(x, rate, atten_lim_db=limit) for x in work.T], axis=1)
        applied.append("denoise_deepfilternet3")

    # 3. Zero-phase mains hum harmonic notch filter
    hum_hz = float(step.get("hum_hz", 0.0))
    skipped = []
    if hum_hz > 0:
        n_harm = int(step.get("hum_harmonics", 4))
        frequencies = [hum_hz * k for k in range(1, n_harm + 1) if hum_hz * k < 0.48 * rate]
        skipped = _protected_harmonics(dry, rate, frequencies)
        protected = {row["hz"] for row in skipped}
        notched = 0
        for freq in frequencies:
            if freq in protected:
                continue
            b, a = iirnotch(freq, Q=35.0, fs=rate)
            padlen = min(3 * max(len(a), len(b)), len(work) - 1)
            if padlen > 1:
                work = filtfilt(b, a, work, axis=0, padlen=padlen)
                notched += 1
        if notched:
            applied.append(f"hum_notch_{hum_hz:g}hz_x{notched}")

    # 4. Optional zero-phase subsonic highpass
    hp_hz = float(step.get("highpass_hz", 0.0))
    if hp_hz > 0:
        if hp_hz >= 0.48 * rate:
            raise ValueError(f"highpass_hz ({hp_hz}) must be below Nyquist ({rate / 2} Hz)")
        sos = butter(2, hp_hz, btype="highpass", fs=rate, output="sos")
        padlen = min(18, len(work) - 1)
        if padlen > 1:
            work = sosfiltfilt(sos, work, axis=0, padlen=padlen)
            applied.append(f"highpass_{hp_hz:g}hz")

    # Re-center DC and apply peak ceiling / optional normalization
    work -= np.mean(work, axis=0, keepdims=True)
    peak = float(np.max(np.abs(work)))
    if not math.isfinite(peak) or peak < 1e-6:
        raise ValueError("repaired audio is silent or non-finite")

    ceiling_lin = min(32766.0 / 32768.0, 10.0 ** (float(step.get("peak_dbfs", -1.5)) / 20.0))
    gain = 1.0
    if step.get("normalize", False) or peak > ceiling_lin:
        gain = ceiling_lin / peak
        work = work * gain

    pcm_out = np.clip(np.rint(work * 32767.0), -32766, 32766).astype("<i2")
    out_wav = dest / "repaired.wav"
    with wave.open(str(out_wav), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm_out.tobytes())

    after_qa = wavcheck.analyze_pcm(pcm_out, rate, bits=16)
    after_norm = pcm_out.astype(np.float64) / 32768.0
    after_floor = _estimate_noise_floor_db(after_norm, rate)
    after_hi = _high_band_rms(after_norm, rate)
    hi_retention = (
        round(after_hi / max(before_hi, 1e-9), 4)
        if (before_hi is not None and after_hi is not None and before_hi > 1e-6)
        else None
    )

    report = {
        "schema": "artpipe.audiorepair.v1",
        "sample_rate": rate,
        "channels": channels,
        "frames": n_frames,
        "seconds": round(n_frames / rate, 6),
        "operations": applied,
        "gain_db": round(20.0 * math.log10(gain), 3),
        "before": {
            "peak_dbfs": before_qa["peak_dbfs"],
            "rms_dbfs": before_qa["rms_dbfs"],
            "clipped_samples": before_qa["clipped_samples"],
            "near_clip_samples": near_clip_in,
            "noise_floor_dbfs": round(before_floor, 2),
            "dc_offset": round(before_dc, 6),
        },
        "after": {
            "peak_dbfs": after_qa["peak_dbfs"],
            "rms_dbfs": after_qa["rms_dbfs"],
            "clipped_samples": after_qa["clipped_samples"],
            "noise_floor_dbfs": round(after_floor, 2),
            "dc_offset": round(float(np.max(np.abs(np.mean(after_norm, axis=0)))), 6),
            "high_band_8k_retention": hi_retention,
        },
    }
    if skipped:
        report["hum_notches_skipped"] = skipped
    (dest / "audiorepair.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return out_wav


def measure(step: dict, path: Path) -> dict:
    del step
    report = json.loads((path.parent / "audiorepair.json").read_text(encoding="utf-8"))
    with wave.open(str(path), "rb") as w:
        ok = (
            w.getnframes() == report["frames"]
            and w.getframerate() == report["sample_rate"]
            and w.getnchannels() == report["channels"]
            and report["after"]["clipped_samples"] == 0
        )
    return {"clean_clock": ok}
